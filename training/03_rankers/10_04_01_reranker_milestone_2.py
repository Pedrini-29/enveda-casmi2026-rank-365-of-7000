# %% [code]
#!/usr/bin/env python3
"""
CASMI 2026 — Path 2 Milestone 2: Unified Top-64 2-Way SMILES TF + Hybrid Monotonic R8 Reranker (GPU T4)
========================================================================================================
Runs fast GPU **2-Way SMILES Teacher-Forced Cross-Scoring (`SMI_FWD` + `SMI_REV` ONLY)** directly
on top of your Milestone 1 exported `hybrid_top64_{VAL,NP-1SPEC,NP-XPOL}.parquet` shortlists
(~1–2 min total on a Kaggle GPU T4 — ZERO beam search, ZERO RDKit FP recomputation!), then trains
and benchmarks the **Hybrid Monotonic R8 Meta-Ranker** (`ListNet`, `Shallow LGB`, `Blends`) on
5-fold OOF `VAL` and untouched transfer to `NP-1SPEC` & `NP-XPOL`.

Key Upgrades Built In:
  1. Uses full `max_len = net.max_len` (64 tokens, NOT 36) so long retrieved natural products
     are scored cleanly by both `SMI_FWD` and `SMI_REV`.
  2. Exact `true_ik14` alignment against `train.parquet` (zero index drift):
       - `VAL` & `NP-1SPEC`: primary anchor spectrum (exact parity with single-spectrum harvests)
       - `NP-XPOL`: evaluates BOTH XPOL-packed TF and Multi-Spectrum TF (50% packed + 50% indiv)
  3. Automatic **Class-3 Novel Molecule Safety Audit**: breaks down `VAL` MRR@25 by provenance
     (`Both`, `RetOnly [Class 2]`, `DeNovoOnly [Class 3 Proxy]`) so you can verify `in_ret`
     never crushes truly novel de novo compounds.
  4. Exports ready-to-deploy artifacts to `/kaggle/working/path2_m2_hybrid_reranker/`:
       - `reranker_hybrid_path2_v1.pkl`      -> Drop straight into the Path-2 Hybrid submission script!
       - `hybrid_top64_tf_{split}.parquet`   -> Ready for Milestone 3 (Tier-0) & Milestone 4 (GLACIER)!

Kaggle Setup:
  - Accelerator    : GPU T4 (or P100 / L4) — ~2–3 min total
  - Internet       : OFF (or ON)
  - Utility Script : `ape_tokenizer_v2` attached via File -> Add Utility Script
  - Inputs         :
      1. `enveda-CASMI26-molecule-id-mass-spectra` (`train.parquet`)
      2. Milestone 1 output (`hybrid_top64_VAL.parquet`, `hybrid_top64_NP-1SPEC.parquet`, `hybrid_top64_NP-XPOL.parquet`)
      3. `10-02-v5-5` (`best_v5_5_final_listdpo.pt`)
      4. `10-02-v5-5-reversed` (`best_v5_5_rev_final_listdpo.pt`)
      5. `04-tokenizer-vocabulary-training` (`trained_vocabulary.json`)
"""

# ==============================================================================
# [0/7] DEPENDENCIES, HARDWARE SETUP & CONFIGURATION
# ==============================================================================
import os
import re
import gc
import sys
import glob
import json
import math
import time
import pickle
import random
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
    _HAS_LGB = True
except Exception:
    lgb = None
    _HAS_LGB = False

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
use_amp   = (device.type == "cuda")
has_bf16  = use_amp and (torch.cuda.get_device_capability()[0] >= 8)
amp_dtype = torch.bfloat16 if has_bf16 else torch.float16

TF_MODEL_SPECS = {
    "SMI_FWD": {
        "ckpt_path":  "/kaggle/input/notebooks/lorenzopedrini/10-02-v5-5/best_v5_5_final_listdpo.pt",
        "vocab_path": "/kaggle/input/notebooks/lorenzopedrini/04-tokenizer-vocabulary-training/trained_vocabulary.json",
        "grammar":    "smiles",
        "direction":  "forward",
        "rev_mode":   "none",
        "tf_weight":  0.52,
    },
    "SMI_REV": {
        "ckpt_path":  "/kaggle/input/notebooks/lorenzopedrini/10-02-v5-5-reversed/best_v5_5_rev_final_listdpo.pt",
        "vocab_path": "/kaggle/input/notebooks/lorenzopedrini/04-tokenizer-vocabulary-training/trained_vocabulary.json",
        "grammar":    "smiles",
        "direction":  "reverse",
        "rev_mode":   "token",
        "tf_weight":  0.48,
    },
}

CFG = {
    "OUT_DIR":             "/kaggle/working/path2_m2_hybrid_reranker",
    "TRAIN_PARQUET_PATH":  None,  # Auto-discovered under /kaggle/input
    "SPLITS":              ("VAL", "NP-1SPEC", "NP-XPOL"),

    # Spectral Packing & TF Scoring Constants (Exact v5.5 Parity)
    "MAX_PRECURSOR_MZ":    3000.0,
    "CE_EV_SCALE":         200.0,
    "MAX_PEAKS":           76,
    "MIN_INTENSITY":       0.001,
    "MAX_SPECS_PER_PACK":  3,
    "TF_MAX_INDIV_SPECS":  3,     # Used on NP-XPOL for Multi-Spec TF (50% packed + 50% indiv)
    "TF_PACK_WEIGHT":      0.50,
    "BEAM_LEN_ALPHA":      0.60,
    "TF_SEQ_BATCH_SIZE":   256,

    # Meta-Ranker CV & Regularization
    "N_FOLDS":             5,
    "LISTNET_L2":          1.5,
    "CPU_JOBS":            4,
    "STRICT_CKPT_AUDIT":   True,
}

STRUCT_CLS_SPECS = [
    ("rings", 8), ("arom_rings", 6), ("n_N", 8),
    ("n_O", 12), ("n_S", 4), ("n_hal", 6), ("has_P", 2),
]
STRUCT_CLS_TOTAL = sum(c for _, c in STRUCT_CLS_SPECS)
os.makedirs(CFG["OUT_DIR"], exist_ok=True)

print("=" * 108)
print(f"[MILESTONE 2] Unified Top-64 2-Way SMILES TF + Hybrid Monotonic R8 | Device: {device} | AMP: {amp_dtype if use_amp else 'FP32'}")
print(f"[MILESTONE 2] LightGBM={_HAS_LGB} | APE_Util={_HAS_APE_UTIL} | HF_Tok={_HAS_HF_TOK}")
if device.type == "cuda":
    print(f"[MILESTONE 2] GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/(1024**3):.1f} GB)")
else:
    print("[WARN!!] Running on CPU — switch Kaggle Accelerator to GPU T4 for ~2-minute runtime!")
print("=" * 108)


# ==============================================================================
# [1/7] SYMLINK-SAFE ARTIFACT DISCOVERY, PHYSICS & UNIVERSAL TOKENIZER
# ==============================================================================
def find_file_walk(exact_candidates, target_filename, search_roots=("/kaggle/working", "/kaggle/input", ".")):
    for p in exact_candidates:
        if p and os.path.isfile(p):
            return p
    found = []
    seen_real = set()
    for root_dir in search_roots:
        if not root_dir or not os.path.exists(root_dir):
            continue
        for dirpath, dirnames, filenames in os.walk(root_dir, followlinks=True):
            real_d = os.path.realpath(dirpath)
            if real_d in seen_real:
                dirnames[:] = []
                continue
            seen_real.add(real_d)
            if target_filename in filenames:
                found.append(os.path.join(dirpath, target_filename))
    return sorted(found)[0] if found else None


def discover_m1_top64_parquets(search_roots=("/kaggle/working", "/kaggle/input", ".")):
    found = {}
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
            for sp in CFG["SPLITS"]:
                fn = f"hybrid_top64_{sp}.parquet"
                if fn in filenames and sp not in found:
                    found[sp] = os.path.join(dirpath, fn)
    return found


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
    ce_col = next((c for c in ("collision_energy_ev", "collision_energy", "ce_ev") if c in df.columns), None)
    if ce_col is None:
        return out
    for i, entry in enumerate(df[ce_col].tolist()):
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


def swap_smiles_parens(s: str) -> str:
    return s.translate(str.maketrans("()", ")("))


class UniversalMolTokenizer:
    def __init__(self, vocab_path, grammar="smiles", expected_vocab_size=None, cfg_hint=None):
        self.vocab_path = vocab_path
        self.grammar = grammar.lower()
        self.backend = None
        self.backend_kind = "json"
        self.bos_id = int((cfg_hint or {}).get("BOS_IDX", 0))
        self.pad_id = int((cfg_hint or {}).get("PAD_IDX", 1))
        self.eos_id = int((cfg_hint or {}).get("EOS_IDX", 2))
        self.unk_id = None
        self.id2tok = []
        self.tok2id = {}

        if not os.path.exists(vocab_path):
            raise FileNotFoundError(f"Tokenizer vocab not found: {vocab_path}")

        exp_v = int(expected_vocab_size) if expected_vocab_size is not None else None
        loaded = False

        if self.grammar == "smiles" and _HAS_APE_UTIL:
            tok = self._try_load_ape(vocab_path)
            if tok is not None and (exp_v is None or len(tok) == exp_v):
                self.backend = tok
                self.backend_kind = "ape"
                self.bos_id = int(getattr(tok, "bos_token_id", self.bos_id))
                self.pad_id = int(getattr(tok, "pad_token_id", self.pad_id))
                self.eos_id = int(getattr(tok, "eos_token_id", self.eos_id))
                unk = getattr(tok, "unk_token_id", None)
                self.unk_id = int(unk) if unk is not None else None
                self.id2tok = [self._ape_id_to_str(tok, i) for i in range(len(tok))]
                loaded = True

        if (not loaded) and _HAS_HF_TOK:
            try:
                hf_tok = HFTokenizer.from_file(vocab_path)
                if hf_tok is not None and (exp_v is None or hf_tok.get_vocab_size() == exp_v):
                    self.backend = hf_tok
                    self.backend_kind = "hf"
                    self.id2tok = [hf_tok.id_to_token(i) or "" for i in range(hf_tok.get_vocab_size())]
                    self._detect_specials(cfg_hint)
                    loaded = True
            except Exception:
                pass

        if not loaded:
            with open(vocab_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            vocab_map = None
            if isinstance(raw, dict):
                if "model" in raw and isinstance(raw["model"], dict) and "vocab" in raw["model"]:
                    vocab_map = raw["model"]["vocab"]
                elif "vocab" in raw and isinstance(raw["vocab"], dict):
                    vocab_map = raw["vocab"]
                elif "id2tok" in raw and isinstance(raw["id2tok"], list):
                    self.id2tok = [str(x) for x in raw["id2tok"]]
                elif all(isinstance(v, int) for v in raw.values()):
                    vocab_map = raw
            elif isinstance(raw, list):
                self.id2tok = [str(x) for x in raw]
            if vocab_map is not None:
                max_id = max(int(v) for v in vocab_map.values())
                self.id2tok = [""] * (max_id + 1)
                for k, v in vocab_map.items():
                    self.id2tok[int(v)] = str(k)
            self._detect_specials(cfg_hint)

        if exp_v is not None and len(self.id2tok) != exp_v:
            raise RuntimeError(f"Tokenizer vocab={len(self.id2tok)} != expected={exp_v} for {vocab_path}")

        special_ids = {self.bos_id, self.pad_id, self.eos_id}
        if self.unk_id is not None:
            special_ids.add(self.unk_id)
        for i, t in enumerate(self.id2tok):
            if t and i not in special_ids and t not in self.tok2id:
                self.tok2id[t] = i
        self._sorted_vocab_toks = sorted(self.tok2id.keys(), key=len, reverse=True)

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

    def _detect_specials(self, cfg_hint):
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

    def _greedy_longest_match_ids(self, text: str):
        ids, pos, L = [], 0, len(text)
        while pos < L:
            matched = False
            for tok in self._sorted_vocab_toks:
                if text.startswith(tok, pos):
                    ids.append(self.tok2id[tok])
                    pos += len(tok)
                    matched = True
                    break
            if not matched:
                return None
        return ids

    def _encode_forward_smiles_ids(self, smi: str):
        if self.backend_kind == "ape" and self.backend is not None:
            raw_ids = None
            for em in ("encode", "encode_smiles", "tokenize_to_ids"):
                if hasattr(self.backend, em):
                    try:
                        res = getattr(self.backend, em)(smi)
                        if hasattr(res, "ids"):
                            res = res.ids
                        if isinstance(res, (list, tuple, np.ndarray)):
                            raw_ids = [int(x) for x in res]
                            break
                    except Exception:
                        pass
            if raw_ids is None and hasattr(self.backend, "tokenize") and hasattr(self.backend, "convert_tokens_to_ids"):
                try:
                    raw_ids = [int(x) for x in self.backend.convert_tokens_to_ids(self.backend.tokenize(smi))]
                except Exception:
                    pass
            if raw_ids is not None:
                ids = [t for t in raw_ids if t not in (self.bos_id, self.eos_id, self.pad_id)]
                if self.unk_id is not None and self.unk_id in ids:
                    return None
                if ids:
                    return ids
        if self.backend_kind == "hf" and self.backend is not None:
            try:
                enc = self.backend.encode(smi)
                ids = [int(t) for t in enc.ids if int(t) not in (self.bos_id, self.eos_id, self.pad_id)]
                if self.unk_id is not None and self.unk_id in ids:
                    return None
                if ids:
                    return ids
            except Exception:
                pass
        return self._greedy_longest_match_ids(smi)

    def encode_canonical_smiles_for_model(self, can_smi: str, rev_mode="none", max_len=64):
        if not can_smi or self.grammar != "smiles":
            return None
        s = can_smi
        if rev_mode == "char":
            s = s[::-1]
        elif rev_mode == "char_swap_parens":
            s = swap_smiles_parens(s[::-1])
        ids = self._encode_forward_smiles_ids(s)
        if not ids:
            return None
        if rev_mode == "token":
            ids = ids[::-1]
        full_ids = [self.bos_id] + ids + [self.eos_id]
        if len(full_ids) > int(max_len):
            return None
        return full_ids


# ==============================================================================
# [2/7] UNIVERSAL v5.5 TRANSFORMER (TEACHER-FORCED ENCODE + PARALLEL DECODE)
# ==============================================================================
class SinusoidalMassEncoder(nn.Module):
    def __init__(self, out_dim, num_freqs=32, max_period=2000.0, min_period=0.005):
        super().__init__()
        periods = torch.exp(torch.linspace(math.log(max_period), math.log(min_period), num_freqs))
        self.register_buffer("inv_periods", 1.0 / periods)
        self.proj = nn.Sequential(nn.Linear(1 + 2 * num_freqs, out_dim), nn.LayerNorm(out_dim), nn.SiLU())

    def forward(self, mass_da):
        orig = mass_da.dtype
        mf = mass_da.float()
        ang = torch.remainder(mf.unsqueeze(-1) * self.inv_periods, 1.0) * (2.0 * math.pi)
        return self.proj(torch.cat([(mf / 1000.0).unsqueeze(-1), torch.sin(ang), torch.cos(ang)], dim=-1).to(orig))


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        orig = x.dtype
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(orig) * self.weight.to(orig)


def _make_qk_norm(head_dim, norm_type="layernorm"):
    return RMSNorm(head_dim) if norm_type == "rmsnorm" else nn.LayerNorm(head_dim)


class CrossPolarityPairwiseMassBias2D(nn.Module):
    def __init__(self, enc_layers, n_heads, num_freqs=14, hidden_dim=24, max_period=1000.0, min_period=0.005,
                 in_dim=None, use_ln=False, bias_cap=0.0, shared_across_layers=False, use_layer_scale=False):
        super().__init__()
        self.enc_layers, self.n_heads = enc_layers, n_heads
        self.shared_across_layers = bool(shared_across_layers)
        self.use_layer_scale      = bool(use_layer_scale)
        self.in_dim               = int(in_dim) if in_dim is not None else (3 + 2 * num_freqs)
        self.use_flags            = (self.in_dim >= 3 + 2 * num_freqs)
        self.bias_cap             = float(bias_cap)
        periods = torch.exp(torch.linspace(math.log(max_period), math.log(min_period), num_freqs))
        self.register_buffer("inv_periods", 1.0 / periods)
        self.shared_mlp = (
            nn.Sequential(nn.Linear(self.in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
            if use_ln else nn.Sequential(nn.Linear(self.in_dim, hidden_dim), nn.SiLU())
        )
        out_ch = n_heads if self.shared_across_layers else (enc_layers * n_heads)
        self.layer_head_proj = nn.Linear(hidden_dim, out_ch)
        if self.use_layer_scale:
            self.layer_scale = nn.Parameter(torch.ones(enc_layers, n_heads, 1, 1))

    def forward(self, node_mzs, node_pol, node_shift, node_valid, out_dtype):
        B, N = node_mzs.shape
        dm = (node_mzs.unsqueeze(2) - node_mzs.unsqueeze(1)).float()
        ang = torch.remainder(dm.unsqueeze(-1) * self.inv_periods, 1.0) * (2.0 * math.pi)
        lin = (dm / 1000.0).unsqueeze(-1)
        if self.use_flags:
            sp = ((node_pol.unsqueeze(2) * node_pol.unsqueeze(1)) > 0.5).float().unsqueeze(-1)
            sa = (((node_shift.unsqueeze(2) - node_shift.unsqueeze(1)).abs() < 0.002) & (sp.squeeze(-1) > 0.5)).float().unsqueeze(-1)
            feat = torch.cat([lin, torch.sin(ang), torch.cos(ang), sp, sa], dim=-1)
        else:
            feat = torch.cat([lin, torch.sin(ang), torch.cos(ang)], dim=-1)
        if feat.size(-1) > self.in_dim:
            feat = feat[..., :self.in_dim]
        elif feat.size(-1) < self.in_dim:
            feat = F.pad(feat, (0, self.in_dim - feat.size(-1)), value=0.0)
        bias = self.layer_head_proj(self.shared_mlp(feat.to(out_dtype)))
        bias = bias * (node_valid.unsqueeze(2) & node_valid.unsqueeze(1)).unsqueeze(-1).to(out_dtype)
        if self.shared_across_layers:
            out = bias.permute(0, 3, 1, 2).unsqueeze(1)
            if self.use_layer_scale:
                out = out * self.layer_scale.unsqueeze(0).to(out_dtype)
        else:
            out = bias.view(B, N, N, self.enc_layers, self.n_heads).permute(0, 3, 4, 1, 2)
        if self.bias_cap > 0.0:
            out = (self.bias_cap * torch.tanh(out.float() / self.bias_cap)).to(out_dtype)
        return out.contiguous()


class ResidualPeakSpotlight(nn.Module):
    def __init__(self, dec_layers, n_heads, num_freqs=8, hidden_dim=24, max_period=500.0, min_period=0.5,
                 in_dim=None, use_ln=False, bias_cap=0.0, shared_across_layers=False, use_layer_scale=False):
        super().__init__()
        self.dec_layers, self.n_heads = dec_layers, n_heads
        self.shared_across_layers = bool(shared_across_layers)
        self.use_layer_scale      = bool(use_layer_scale)
        self.in_dim               = int(in_dim) if in_dim is not None else (2 * (1 + 2 * num_freqs))
        self.bias_cap             = float(bias_cap)
        periods = torch.exp(torch.linspace(math.log(max_period), math.log(min_period), num_freqs))
        self.register_buffer("inv_periods", 1.0 / periods)
        self.mlp = (
            nn.Sequential(nn.Linear(self.in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
            if use_ln else nn.Sequential(nn.Linear(self.in_dim, hidden_dim), nn.SiLU())
        )
        out_ch = n_heads if self.shared_across_layers else (dec_layers * n_heads)
        self.out_proj = nn.Linear(hidden_dim, out_ch)
        if self.use_layer_scale:
            self.layer_scale = nn.Parameter(torch.ones(dec_layers, n_heads, 1, 1))

    def forward(self, rem_mass, built_mass, peak_mzs, peak_valid, out_dtype):
        B, Q = rem_mass.shape
        P = peak_mzs.size(1)
        dm_r = rem_mass.float().unsqueeze(-1) - peak_mzs.float().unsqueeze(1)
        dm_b = built_mass.float().unsqueeze(-1) - peak_mzs.float().unsqueeze(1)
        cr = torch.remainder(dm_r.unsqueeze(-1) * self.inv_periods, 1.0) * (2.0 * math.pi)
        cb = torch.remainder(dm_b.unsqueeze(-1) * self.inv_periods, 1.0) * (2.0 * math.pi)
        feat = torch.cat([
            (dm_r / 500.0).unsqueeze(-1), torch.sin(cr), torch.cos(cr),
            (dm_b / 500.0).unsqueeze(-1), torch.sin(cb), torch.cos(cb),
        ], dim=-1)
        if feat.size(-1) > self.in_dim:
            feat = feat[..., :self.in_dim]
        elif feat.size(-1) < self.in_dim:
            feat = F.pad(feat, (0, self.in_dim - feat.size(-1)), value=0.0)
        bias = self.out_proj(self.mlp(feat.to(out_dtype))) * peak_valid[:, None, :, None].to(out_dtype)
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
    def __init__(self, d_model, n_heads, ffn_dim, use_qk_norm=False, qk_norm_type="layernorm"):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.use_qk_norm = bool(use_qk_norm)
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv   = nn.Linear(d_model, 3 * d_model)
        if self.use_qk_norm:
            self.q_norm = _make_qk_norm(self.head_dim, qk_norm_type)
            self.k_norm = _make_qk_norm(self.head_dim, qk_norm_type)
        self.proj  = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Dropout(0.0), nn.Linear(ffn_dim, d_model), nn.Dropout(0.0))

    def forward(self, x, attn_bias_4d, valid_mask):
        B, M, D = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, M, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.use_qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias_4d.to(q.dtype), dropout_p=0.0)
        x = x + self.proj(out.transpose(1, 2).reshape(B, M, D))
        x = x + self.ffn(self.norm2(x))
        return x * valid_mask.unsqueeze(-1).to(x.dtype)


class PreLNDecoderLayerMCT(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim, use_qk_norm=False, qk_norm_type="layernorm"):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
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
        self.ffn    = nn.Sequential(nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Dropout(0.0), nn.Linear(ffn_dim, d_model), nn.Dropout(0.0))

    def precompute_cross_kv(self, mem):
        B, M, D = mem.shape
        kv = self.ca_kv(mem).view(B, M, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k_c, v_c = kv[0], kv[1]
        if self.use_qk_norm:
            k_c = self.ca_k_norm(k_c)
        return k_c, v_c

    def forward_parallel(self, x, causal_mask, mem_k, mem_v, cross_bias_4d):
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        qkv = self.sa_qkv(self.norm1(x)).view(B, T, 3, H, Dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.use_qk_norm:
            q, k = self.sa_q_norm(q), self.sa_k_norm(k)
        sa = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_mask.to(q.dtype), dropout_p=0.0)
        x = x + self.sa_out(sa.transpose(1, 2).reshape(B, T, D))
        q_c = self.ca_q(self.norm2(x)).view(B, T, H, Dh).transpose(1, 2)
        if self.use_qk_norm:
            q_c = self.ca_q_norm(q_c)
        ca = F.scaled_dot_product_attention(q_c, mem_k, mem_v, attn_mask=cross_bias_4d.to(q_c.dtype), dropout_p=0.0)
        x = x + self.ca_out(ca.transpose(1, 2).reshape(B, T, D))
        return x + self.ffn(self.norm3(x))


class SpectralMCTTransformerV55Universal(nn.Module):
    def __init__(
        self, vocab_size, grammar="smiles", direction="forward",
        fp_dim=4096, atom_dim=12, struct_cls_dim=STRUCT_CLS_TOTAL,
        d_model=512, n_heads=8, enc_layers=5, dec_layers=4, ffn_dim=1536,
        mass_freqs=32, pair_freqs=14, pair_hidden=24, pair_in_dim=None, pair_use_ln=False,
        pair_bias_cap=0.0, pair_shared=False, pair_layer_scale=False,
        countdown_freqs=24, spot_freqs=8, spot_hidden=24, spot_in_dim=None, spot_use_ln=False,
        spot_bias_cap=0.0, spot_shared=False, spot_layer_scale=False,
        cd_state_in_dim=13, use_qk_norm=False, qk_norm_type="layernorm",
        cd_gate_mode="raw", cd_gate_max=1.25,
        bos_idx=0, pad_idx=1, eos_idx=2, max_len=64,
        has_smiles_syntax=True, stateful_physics=False, num_phys_states=1,
        pending_buf_name=None, pending_num_states=0, pending_dtype=torch.long,
    ):
        super().__init__()
        self.vocab_size         = vocab_size
        self.grammar            = grammar.lower()
        self.direction          = direction.lower()
        self.d_model            = d_model
        self.dec_layers         = dec_layers
        self.bos_idx, self.pad_idx, self.eos_idx = bos_idx, pad_idx, eos_idx
        self.max_len            = max_len
        self.cd_state_in_dim    = cd_state_in_dim
        self.has_smiles_syntax  = bool(has_smiles_syntax)
        self.stateful_physics   = bool(stateful_physics)
        self.num_phys_states    = int(num_phys_states) if stateful_physics else 1
        self.pending_buf_name   = pending_buf_name
        self.pending_num_states = int(pending_num_states)
        self.cd_gate_mode       = cd_gate_mode
        self.cd_gate_max        = float(cd_gate_max)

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

        mass_d = d_model // 2
        self.mz_enc         = SinusoidalMassEncoder(mass_d, num_freqs=mass_freqs)
        self.nl_enc         = SinusoidalMassEncoder(mass_d, num_freqs=mass_freqs)
        self.prec_m_enc     = SinusoidalMassEncoder(d_model, num_freqs=mass_freqs)
        self.int_ce_pol_enc = nn.Sequential(nn.Linear(7, mass_d), nn.LayerNorm(mass_d), nn.SiLU())
        self.peak_fuse      = nn.Sequential(nn.Linear(mass_d * 3, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.meta_extra_enc = nn.Sequential(nn.Linear(13, d_model // 2), nn.LayerNorm(d_model // 2), nn.SiLU())
        self.meta_fuse      = nn.Sequential(nn.Linear(d_model + d_model // 2, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.reg_tokens     = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)
        self.mod_type_emb   = nn.Embedding(3, d_model)

        self.pair_bias_2d = CrossPolarityPairwiseMassBias2D(
            enc_layers=enc_layers, n_heads=n_heads, num_freqs=pair_freqs, hidden_dim=pair_hidden,
            in_dim=pair_in_dim, use_ln=pair_use_ln, bias_cap=pair_bias_cap,
            shared_across_layers=pair_shared, use_layer_scale=pair_layer_scale,
        )
        self.enc_layers = nn.ModuleList([
            PreLNEncoderLayer2D(d_model, n_heads, ffn_dim, use_qk_norm=use_qk_norm, qk_norm_type=qk_norm_type)
            for _ in range(enc_layers)
        ])
        self.enc_norm  = nn.LayerNorm(d_model)
        self.pool_attn = nn.Linear(d_model, 1)
        self.fp_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2), nn.LayerNorm(d_model * 2), nn.GELU(), nn.Dropout(0.0), nn.Linear(d_model * 2, fp_dim),
        )
        self.atom_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, atom_dim),
        )
        self.struct_cls_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.0), nn.Linear(d_model, struct_cls_dim),
        )
        self.fp_prefix_proj = nn.Sequential(
            nn.Linear(fp_dim, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(0.0), nn.Linear(d_model, d_model), nn.LayerNorm(d_model),
        )
        self.atom_struct_prefix_proj = nn.Sequential(
            nn.Linear(atom_dim + struct_cls_dim, d_model // 2), nn.LayerNorm(d_model // 2), nn.SiLU(),
            nn.Linear(d_model // 2, d_model), nn.LayerNorm(d_model),
        )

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
            in_dim=spot_in_dim, use_ln=spot_use_ln, bias_cap=spot_bias_cap,
            shared_across_layers=spot_shared, use_layer_scale=spot_layer_scale,
        )
        self.token_emb        = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_emb          = nn.Embedding(max_len + 2, d_model)
        self.dec_blocks       = nn.ModuleList([
            PreLNDecoderLayerMCT(d_model, n_heads, ffn_dim, use_qk_norm=use_qk_norm, qk_norm_type=qk_norm_type)
            for _ in range(dec_layers)
        ])
        self.dec_norm         = nn.LayerNorm(d_model)
        self.fc_out           = nn.Linear(d_model, vocab_size)
        self.first_token_head = nn.Linear(d_model * 2, vocab_size)

    def effective_cd_gate(self):
        if self.cd_gate_mode == "raw":
            return self.cd_gate
        raw = self.cd_gate_raw.float()
        if self.cd_gate_mode == "tanh":    return self.cd_gate_max * torch.tanh(raw)
        if self.cd_gate_mode == "sigmoid": return self.cd_gate_max * torch.sigmoid(raw)
        return raw

    @staticmethod
    def struct_logits_to_probs(struct_logits):
        probs, off = [], 0
        for _, nc in STRUCT_CLS_SPECS:
            probs.append(torch.softmax(struct_logits[:, off : off + nc].float(), dim=-1))
            off += nc
        return torch.cat(probs, dim=-1)

    def _pred_elems_9(self, atom_preds):
        return torch.expm1(atom_preds.detach().float().clamp(min=0.0, max=6.0)[:, self._elem9_idx])

    def _lookup_phys(self, buf, tok_ids, enter_state=None):
        if self.stateful_physics:
            return buf[0, tok_ids] if enter_state is None else buf[enter_state.long().clamp(0, self.num_phys_states - 1), tok_ids]
        return buf[tok_ids]

    def _compute_fuel_embedding(self, rem_exp_mass, rem_heavy_mass, cum_elems, pred_elems_9,
                                neutral_M_q, open_parens, open_rings_cnt, out_dtype):
        rem_elems = ((pred_elems_9.unsqueeze(1) - cum_elems) / 10.0).clamp(-5.0, 5.0)
        rem_n_par = ((torch.round(neutral_M_q).long() - cum_elems[:, :, 1].long()) & 1).float().unsqueeze(-1)
        prog      = (1.0 - rem_exp_mass / neutral_M_q.clamp(min=10.0)).clamp(-0.5, 1.5).unsqueeze(-1)
        p_norm    = (open_parens.clamp(min=0, max=10).float() / 5.0).unsqueeze(-1)
        r_norm    = (open_rings_cnt.clamp(min=0, max=10).float() / 5.0).unsqueeze(-1)
        state_vec = torch.cat([rem_elems, rem_n_par, p_norm, r_norm, prog], dim=-1)
        if state_vec.size(-1) > self.cd_state_in_dim:
            state_vec = state_vec[..., :self.cd_state_in_dim]
        elif state_vec.size(-1) < self.cd_state_in_dim:
            state_vec = F.pad(state_vec, (0, self.cd_state_in_dim - state_vec.size(-1)), value=0.0)
        e_rem = self.cd_rem_exp_enc(rem_exp_mass.to(out_dtype))
        e_hvy = self.cd_rem_heavy_enc(rem_heavy_mass.to(out_dtype))
        e_st  = self.cd_state_enc(state_vec.to(out_dtype))
        return self.effective_cd_gate().to(out_dtype) * self.cd_fuse(torch.cat([e_rem, e_hvy, e_st], dim=-1))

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

        int_feats = torch.stack([inten, torch.sqrt(inten + 1e-8), torch.log1p(inten * 100.0) / 5.0, pk_ce, has_pce, pk_pol, pk_shf], dim=-1)
        peak_toks = self.peak_fuse(torch.cat([self.mz_enc(mz_da), self.nl_enc(nl_da), self.int_ce_pol_enc(int_feats)], dim=-1))
        peak_toks = peak_toks + self.mod_type_emb(torch.ones((1, P), dtype=torch.long, device=dev))
        meta_tok  = self.meta_fuse(torch.cat([
            self.prec_m_enc(precursor[:, 0]),
            self.meta_extra_enc(torch.cat([precursor[:, 1:], ionization, ce], dim=-1)),
        ], dim=-1)).unsqueeze(1) + self.mod_type_emb(torch.zeros((1, 1), dtype=torch.long, device=dev))
        reg_toks  = self.reg_tokens.expand(B, -1, -1).to(meta_tok.dtype) + self.mod_type_emb(torch.full((1, 3), 2, dtype=torch.long, device=dev))

        mem = torch.cat([meta_tok, peak_toks, reg_toks], dim=1)
        mem_valid = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=dev), s_valid, torch.ones((B, 3), dtype=torch.bool, device=dev)], dim=1)
        node_mzs   = torch.cat([raw_mz.unsqueeze(1), mz_da], dim=1)
        node_pol   = torch.cat([(ionization[:, 0:1] - ionization[:, 1:2]), pk_pol], dim=1)
        node_shift = torch.cat([precursor[:, 1:2], pk_shf], dim=1)
        node_valid = torch.cat([(raw_mz > 0.5).unsqueeze(1), s_valid], dim=1)

        pw_80 = F.pad(self.pair_bias_2d(node_mzs, node_pol, node_shift, node_valid, out_dtype=mem.dtype), (0, 3, 0, 3), value=0.0)
        dec_mem_bias = torch.zeros((B, 1, 1, mem.size(1)), dtype=mem.dtype, device=dev).masked_fill(~mem_valid[:, None, None, :], -1e4)

        pw_shared = (pw_80.size(1) == 1)
        for l_idx, layer in enumerate(self.enc_layers):
            mem = layer(mem, (pw_80[:, 0] if pw_shared else pw_80[:, l_idx]) + dec_mem_bias, mem_valid)
        mem = self.enc_norm(mem) * mem_valid.unsqueeze(-1).to(mem.dtype)

        attn_w  = torch.softmax(self.pool_attn(mem).float().masked_fill(~mem_valid.unsqueeze(-1), -1e9), dim=1) * mem_valid.unsqueeze(-1).float()
        summary = torch.cat([mem[:, 0, :], torch.sum(mem * attn_w.to(mem.dtype), dim=1)], dim=-1)

        fp_logits     = self.fp_head(summary)
        atom_preds    = self.atom_head(summary)
        struct_logits = self.struct_cls_head(summary)
        fp_tok = self.fp_prefix_proj(torch.sigmoid(fp_logits.detach().float()).to(mem.dtype)).unsqueeze(1)
        as_tok = self.atom_struct_prefix_proj(
            torch.cat([atom_preds.detach().float(), self.struct_logits_to_probs(struct_logits.detach())], dim=-1).to(mem.dtype)
        ).unsqueeze(1)

        split_idx = 1 + P + 1
        dec_mem = torch.cat([
            mem[:, :split_idx, :],
            mem[:, split_idx : split_idx + 1, :] + fp_tok,
            mem[:, split_idx + 1 : split_idx + 2, :] + as_tok,
        ], dim=1)
        return {
            "dec_mem": dec_mem, "dec_mem_bias": dec_mem_bias, "summary": summary,
            "atom_preds": atom_preds, "neutral_M": precursor[:, 0].float(),
            "peak_mzs": mz_da.float(), "peak_valid": s_valid,
        }

    def decode_from_memory(self, enc_pack, in_toks):
        B, T = in_toks.shape
        dev = in_toks.device
        dec_mem      = enc_pack["dec_mem"]
        dec_mem_bias = enc_pack["dec_mem_bias"]
        summary      = enc_pack["summary"]
        neutral_M    = enc_pack["neutral_M"]
        peak_mzs     = enc_pack["peak_mzs"]
        peak_valid   = enc_pack["peak_valid"]
        pred_elems_9 = self._pred_elems_9(enc_pack["atom_preds"])
        cross_kvs    = [blk.precompute_cross_kv(dec_mem) for blk in self.dec_blocks]

        exp_m   = torch.zeros((B, T), dtype=torch.float32, device=dev)
        hvy_m   = torch.zeros((B, T), dtype=torch.float32, device=dev)
        elems   = torch.zeros((B, T, 9), dtype=torch.float32, device=dev)
        parens  = torch.zeros((B, T), dtype=torch.int32, device=dev)
        open_rg = torch.zeros((B, T), dtype=torch.int32, device=dev)

        if T > 1:
            cur_exp = torch.zeros(B, dtype=torch.float32, device=dev)
            cur_hvy = torch.zeros(B, dtype=torch.float32, device=dev)
            cur_elm = torch.zeros((B, 9), dtype=torch.float32, device=dev)
            cur_par = torch.zeros(B, dtype=torch.int32, device=dev)
            cur_rng = torch.zeros(B, dtype=torch.int32, device=dev)
            for t in range(1, T):
                tok_prev = in_toks[:, t]
                cur_exp  = cur_exp + self._lookup_phys(self.tok_exp_tot_mass, tok_prev)
                cur_hvy  = cur_hvy + self._lookup_phys(self.tok_heavy_mass,   tok_prev)
                cur_elm  = cur_elm + self._lookup_phys(self.tok_elem_counts,  tok_prev)
                cur_par  = cur_par + self.tok_delta_paren[tok_prev]
                cur_rng  = torch.bitwise_xor(cur_rng, self.tok_ring_xor[tok_prev])
                exp_m[:, t]   = cur_exp
                hvy_m[:, t]   = cur_hvy
                elems[:, t]   = cur_elm
                parens[:, t]  = cur_par
                open_rg[:, t] = ((cur_rng.unsqueeze(-1) >> self._ring_bit_shifts) & 1).sum(dim=-1)

        nm_T      = neutral_M.unsqueeze(1).expand(B, T)
        rem_exp   = nm_T - exp_m
        rem_heavy = nm_T - hvy_m
        pos_ids   = torch.arange(T, dtype=torch.long, device=dev).unsqueeze(0).expand(B, T)
        base_x    = self.token_emb(in_toks) + self.pos_emb(pos_ids)
        x = base_x + self._compute_fuel_embedding(rem_exp, rem_heavy, elems, pred_elems_9, nm_T, parens, open_rg, base_x.dtype)

        spot = self.peak_spotlight(rem_exp, exp_m, peak_mzs, peak_valid, dec_mem.dtype)
        spot_shared = (spot.size(1) == 1)
        causal_mask = torch.triu(torch.full((T, T), -1e4, dtype=dec_mem.dtype, device=dev), diagonal=1).unsqueeze(0).unsqueeze(0)

        for l_idx, blk in enumerate(self.dec_blocks):
            x = blk.forward_parallel(
                x, causal_mask, cross_kvs[l_idx][0], cross_kvs[l_idx][1],
                dec_mem_bias + (spot[:, 0] if spot_shared else spot[:, l_idx]),
            )
        logits = self.fc_out(self.dec_norm(x)).float()
        logits[:, 0, :] = logits[:, 0, :] + self.first_token_head(summary).float()
        return logits

    @torch.no_grad()
    def sequence_logprob_from_memory(self, enc_pack, token_id_lists, len_alpha=0.60):
        if not token_id_lists:
            return np.zeros((0,), dtype=np.float32)
        dev = enc_pack["dec_mem"].device
        bs_seq = int(CFG["TF_SEQ_BATCH_SIZE"])
        out_scores = []
        for s0 in range(0, len(token_id_lists), bs_seq):
            chunk = token_id_lists[s0 : s0 + bs_seq]
            M = len(chunk)
            max_t = max(len(seq) - 1 for seq in chunk)
            in_toks  = torch.full((M, max_t), self.pad_idx, dtype=torch.long, device=dev)
            tgt_toks = torch.full((M, max_t), self.pad_idx, dtype=torch.long, device=dev)
            lengths  = torch.zeros((M,), dtype=torch.float32, device=dev)
            for i, seq in enumerate(chunk):
                L = len(seq) - 1
                in_toks[i, :L]  = torch.tensor(seq[:-1], dtype=torch.long, device=dev)
                tgt_toks[i, :L] = torch.tensor(seq[1:],  dtype=torch.long, device=dev)
                lengths[i]      = float(L)
            exp_pack = {
                "dec_mem":      enc_pack["dec_mem"].expand(M, -1, -1),
                "dec_mem_bias": enc_pack["dec_mem_bias"].expand(M, -1, -1, -1),
                "summary":      enc_pack["summary"].expand(M, -1),
                "atom_preds":   enc_pack["atom_preds"].expand(M, -1),
                "neutral_M":    enc_pack["neutral_M"].expand(M),
                "peak_mzs":     enc_pack["peak_mzs"].expand(M, -1),
                "peak_valid":   enc_pack["peak_valid"].expand(M, -1),
            }
            logits = self.decode_from_memory(exp_pack, in_toks)
            log_p  = F.log_softmax(logits, dim=-1)
            tok_lp = torch.gather(log_p, 2, tgt_toks.unsqueeze(-1)).squeeze(-1)
            valid_m = (tgt_toks != self.pad_idx).float()
            norm_lp = (tok_lp * valid_m).sum(dim=1) / (lengths.clamp(min=1.0) ** float(len_alpha))
            out_scores.append(norm_lp.cpu().numpy())
        return np.concatenate(out_scores, axis=0)


def _clean_state_dict_prefixes(sd_raw):
    out = {}
    for k, v in sd_raw.items():
        nk = k
        for pref in ("_orig_mod.", "module."):
            if nk.startswith(pref):
                nk = nk[len(pref):]
        out[nk] = v
    return out


def load_v55_checkpoint_auto(name, spec):
    path = find_file_walk([spec["ckpt_path"]], os.path.basename(spec["ckpt_path"]))
    vocab_path = find_file_walk([spec["vocab_path"]], os.path.basename(spec["vocab_path"]))
    assert path and os.path.exists(path), f"[{name}] Checkpoint not found: {spec['ckpt_path']}"
    assert vocab_path and os.path.exists(vocab_path), f"[{name}] Vocab not found: {spec['vocab_path']}"

    ckpt  = torch.load(path, map_location="cpu", weights_only=False)
    sd    = _clean_state_dict_prefixes(ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt)
    c_cfg = ckpt.get("cfg", {}) if isinstance(ckpt, dict) else {}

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
    spot_freqs     = int(sd["peak_spotlight.inv_periods"].shape[0])
    spot_in_dim    = int(sd["peak_spotlight.mlp.0.weight"].shape[1])
    spot_hidden    = int(sd["peak_spotlight.mlp.0.weight"].shape[0])
    spot_use_ln    = ("peak_spotlight.mlp.1.weight" in sd and sd["peak_spotlight.mlp.1.weight"].ndim == 1)
    cd_state_in    = int(sd["cd_state_enc.0.weight"].shape[1])
    n_heads        = int(c_cfg.get("N_HEADS", 8))
    use_qk_norm    = ("enc_layers.0.q_norm.weight" in sd and "enc_layers.0.k_norm.weight" in sd)
    qk_norm_type   = "layernorm" if ("enc_layers.0.q_norm.bias" in sd) else "rmsnorm"
    cd_gate_mode   = "raw" if "cd_gate" in sd else "tanh"

    tokenizer = UniversalMolTokenizer(vocab_path, grammar=spec["grammar"], expected_vocab_size=vocab_size, cfg_hint=c_cfg)
    net = SpectralMCTTransformerV55Universal(
        vocab_size=vocab_size, grammar=spec["grammar"], direction=spec["direction"],
        fp_dim=fp_dim, atom_dim=atom_dim, struct_cls_dim=struct_cls_dim,
        d_model=d_model, n_heads=n_heads, enc_layers=enc_layers, dec_layers=dec_layers, ffn_dim=ffn_dim,
        mass_freqs=mass_freqs, pair_freqs=pair_freqs, pair_hidden=pair_hidden, pair_in_dim=pair_in_dim, pair_use_ln=pair_use_ln,
        countdown_freqs=countdown_freqs, spot_freqs=spot_freqs, spot_hidden=spot_hidden, spot_in_dim=spot_in_dim, spot_use_ln=spot_use_ln,
        cd_state_in_dim=cd_state_in, use_qk_norm=use_qk_norm, qk_norm_type=qk_norm_type, cd_gate_mode=cd_gate_mode,
        bos_idx=tokenizer.bos_id, pad_idx=tokenizer.pad_id, eos_idx=tokenizer.eos_id, max_len=max_len,
    )
    missing, unexpected = net.load_state_dict(sd, strict=False)
    net.eval()
    nb_miss = [k for k in missing    if not k.startswith(("tok_", "_"))]
    nb_unex = [k for k in unexpected if not k.startswith(("tok_", "_"))]
    if (nb_miss or nb_unex) and CFG["STRICT_CKPT_AUDIT"]:
        raise RuntimeError(f"[{name}] Strict audit failed! missing={nb_miss[:8]} unexpected={nb_unex[:8]}")
    print(f"  [LOADED {name:<7}] V={vocab_size:,}({tokenizer.backend_kind}) | max_len={max_len} | Params={sum(p.numel() for p in net.parameters()):,} [OK]")
    return net, tokenizer


# ==============================================================================
# [3/7] FAST TARGETED SPECTRAL LOADER FROM `train.parquet` (EXACT `true_ik14` MAP)
# ==============================================================================
def load_target_spectra_tensors(train_parquet_path, needed_ik14_set):
    """
    Streams `train.parquet` row-group by row-group and extracts ONLY rows whose `inchikey14`
    is in `needed_ik14_set` (~1,274 mols -> ~11k rows out of 2.54M, < 15s and < 100 MB RAM!).
    """
    t0 = time.time()
    pf = pq.ParquetFile(train_parquet_path)
    cols = set(pf.schema_arrow.names)

    ik_col  = next((c for c in ("inchikey14", "inchikey") if c in cols), None)
    mz_col  = next((c for c in ("ms2_mzs", "mzs", "peaks_mz") if c in cols), None)
    int_col = next((c for c in ("ms2_normalized_intensities", "ms2_intensities", "intensities") if c in cols), None)
    ce_col  = next((c for c in ("collision_energy_ev", "collision_energy", "ce_ev") if c in cols), None)
    lib_col = next((c for c in ("ingest_lib", "library", "source") if c in cols), None)
    assert ik_col and mz_col and int_col, f"Missing core columns in {train_parquet_path}: {sorted(cols)}"

    read_cols = [c for c in [ik_col, "precursor_mz", "adduct", "ionization_mode", ce_col, lib_col, mz_col, int_col] if c and c in cols]
    dfs = []
    for rg in range(pf.num_row_groups):
        t_ik = pf.read_row_group(rg, columns=[ik_col]).to_pandas()[ik_col].astype(str).str.slice(0, 14)
        mask = t_ik.isin(needed_ik14_set).to_numpy()
        if np.any(mask):
            df_rg = pf.read_row_group(rg, columns=read_cols).to_pandas()
            df_rg = df_rg.loc[mask].copy()
            df_rg["ik14"] = t_ik.to_numpy()[mask]
            dfs.append(df_rg)

    sub_df = pd.concat(dfs, ignore_index=True)
    N = len(sub_df)
    max_peaks = CFG["MAX_PEAKS"]
    min_int   = CFG["MIN_INTENSITY"]
    max_mz    = CFG["MAX_PRECURSOR_MZ"]

    spectra = np.zeros((N, max_peaks, 4), dtype=np.float32)
    raw_mz  = np.nan_to_num(sub_df["precursor_mz"].to_numpy(dtype=np.float64), nan=0.0)

    if "adduct" in sub_df.columns:
        adducts = sub_df["adduct"]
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
        z, n = np.ones(N, dtype=np.float64), np.ones(N, dtype=np.float64)
        is_prot, is_sod = np.ones(N, dtype=np.float32), np.zeros(N, dtype=np.float32)

    adduct_shift = np.clip(raw_mz - corr_mz, -500.0, 500.0) / 200.0
    nominal_m    = np.round(corr_mz)
    mass_defect  = np.clip(corr_mz - nominal_m, -0.5, 0.5)
    n_parity     = (nominal_m.astype(np.int64) % 2).astype(np.float32)
    is_multimer  = (n > 1.5).astype(np.float32)
    precursor = np.stack([
        corr_mz, adduct_shift, mass_defect, n_parity, z / 3.0, is_multimer, is_prot, is_sod
    ], axis=1).astype(np.float32)

    ion_s = sub_df["ionization_mode"].astype(str).str.lower() if "ionization_mode" in sub_df.columns else pd.Series(["positive"] * N)
    ionization = np.stack([
        ion_s.str.contains(r"pos|\+").to_numpy(dtype=np.float32),
        ion_s.str.contains(r"neg|-").to_numpy(dtype=np.float32),
    ], axis=1).astype(np.float32)
    ce = parse_clean_collision_energy(sub_df)

    mzs_col  = sub_df[mz_col].tolist()
    ints_col = sub_df[int_col].tolist()
    for i in range(N):
        mzs  = np.asarray(mzs_col[i], dtype=np.float64)
        ints = np.asarray(ints_col[i], dtype=np.float32)
        if mzs.size == 0 or ints.size == 0:
            continue
        L = min(mzs.size, ints.size)
        mzs, ints = mzs[:L], ints[:L]
        imax = float(np.max(ints)) if ints.size else 0.0
        if imax > 1.001:
            ints = ints / (imax + 1e-12)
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

    # Group row indices by `ik14` (and separate `enveda-np-examples` rows for NP splits)
    ik_to_rows_all = defaultdict(list)
    ik_to_rows_np  = defaultdict(list)
    libs = sub_df[lib_col].astype(str).tolist() if lib_col and lib_col in sub_df.columns else [""] * N
    for idx_i, (ik, lb) in enumerate(zip(sub_df["ik14"].tolist(), libs)):
        ik_to_rows_all[ik].append(idx_i)
        if lb == "enveda-np-examples":
            ik_to_rows_np[ik].append(idx_i)

    print(f"[SPECTRA LOADED in {time.time()-t0:.1f}s] Matched {N:,} spectra across {len(ik_to_rows_all):,}/{len(needed_ik14_set):,} unique target molecules")
    return {
        "spectra":        torch.from_numpy(spectra),
        "precursor":      torch.from_numpy(precursor),
        "raw_mz":         torch.from_numpy(raw_mz.astype(np.float32)),
        "ionization":     torch.from_numpy(ionization),
        "ce":             torch.from_numpy(ce),
        "n_peaks":        spectra[:, :, 3].sum(axis=1).astype(np.int32),
        "ik_to_rows_all": ik_to_rows_all,
        "ik_to_rows_np":  ik_to_rows_np,
    }


def _pack_rows_to_view(spec_dict, chosen_rows, max_peaks=76):
    r0   = chosen_rows[0]
    prec = spec_dict["precursor"][r0]
    rmz  = spec_dict["raw_mz"][r0]
    ion  = spec_dict["ionization"][r0].clone()
    ce   = spec_dict["ce"][r0].clone()
    if len(chosen_rows) == 1:
        return expand_spec4_to_spec7(spec_dict["spectra"][r0], ce, ion, prec), prec, rmz, ion, ce
    expanded = [
        expand_spec4_to_spec7(spec_dict["spectra"][r], spec_dict["ce"][r], spec_dict["ionization"][r], spec_dict["precursor"][r])
        for r in chosen_rows
    ]
    comb = torch.cat(expanded, dim=0)
    key_int = torch.where(comb[:, 6] > 0.5, comb[:, 1], torch.full_like(comb[:, 1], -1.0))
    _, top_idx = torch.topk(key_int, k=max_peaks, dim=0)
    spec = comb[top_idx]
    ion = torch.stack([spec_dict["ionization"][r] for r in chosen_rows], dim=0).max(dim=0).values
    ev_vals = [float(spec_dict["ce"][r, 0]) for r in chosen_rows if spec_dict["ce"][r, 2] > 0.5]
    ce = torch.zeros(4, dtype=torch.float32)
    if ev_vals:
        ce[0] = sum(ev_vals) / len(ev_vals)
        ce[1] = max(ev_vals) - min(ev_vals)
        ce[2] = 1.0
    ce[3] = 1.0
    return spec, prec, rmz, ion, ce


def build_mol_views_for_split(split_name, df_split, spec_dict):
    """
    Returns `{mol_pos: (packed_rows, indiv_rows)}` for every molecule in `df_split`:
      - VAL & NP-1SPEC : single richest protonated/deprotonated anchor spectrum (`packed_rows=[r0]`, `indiv_rows=[]`)
      - NP-XPOL        : XPOL packed view (`<=3` diverse spectra) + up to 3 individual spectra (`indiv_rows`)
    """
    use_np_lib = split_name.startswith("NP-")
    is_xpol    = (split_name == "NP-XPOL")
    max_pack   = int(CFG["MAX_SPECS_PER_PACK"])
    max_indiv  = int(CFG["TF_MAX_INDIV_SPECS"])

    mol_views = {}
    for m_pos, grp in df_split.groupby("mol_pos", sort=True):
        ik = str(grp["true_ik14"].iloc[0])
        rows = spec_dict["ik_to_rows_np"].get(ik) if use_np_lib else None
        if not rows:
            rows = spec_dict["ik_to_rows_all"].get(ik, [])
        if not rows:
            continue
        rows_ranked = sorted(
            rows,
            key=lambda r: (float(spec_dict["precursor"][r, 6]), int(spec_dict["n_peaks"][r])),
            reverse=True,
        )
        if not is_xpol or len(rows_ranked) == 1:
            mol_views[int(m_pos)] = ([rows_ranked[0]], [])
        else:
            chosen = [rows_ranked[0]]
            rem = rows_ranked[1:]
            ion0 = spec_dict["ionization"][chosen[0]]
            opp = [r for r in rem if not torch.equal(spec_dict["ionization"][r], ion0)]
            if opp:
                chosen.append(opp[0])
                rem.remove(opp[0])
            while len(chosen) < max_pack and rem:
                best_r = max(
                    rem,
                    key=lambda r: min(
                        abs(float(spec_dict["ce"][r, 0] - spec_dict["ce"][c, 0]))
                        + 0.25 * (abs(float(spec_dict["raw_mz"][r] - spec_dict["raw_mz"][c])) > 0.05)
                        for c in chosen
                    ),
                )
                chosen.append(best_r)
                rem.remove(best_r)
            mol_views[int(m_pos)] = (chosen, rows_ranked[:max_indiv])
    return mol_views


# ==============================================================================
# [4/7] FAST GPU 2-WAY SMILES TF CROSS-SCORING ON UNIFIED TOP-64 PARQUETS
# ==============================================================================
def run_2way_smiles_tf_on_splits(top64_dfs, spec_dict):
    """
    Runs `SMI_FWD` and `SMI_REV` (full `max_len = net.max_len = 64`) sequentially on GPU
    across every split's unified Top-64 shortlist, attaching raw & normalized TF features.
    """
    split_views = {sp: build_mol_views_for_split(sp, df, spec_dict) for sp, df in top64_dfs.items()}
    raw_tf = {sp: {m: np.full(len(df), np.nan, dtype=np.float32) for m in TF_MODEL_SPECS} for sp, df in top64_dfs.items()}
    raw_tf_xpol_pack_only = {m: np.full(len(top64_dfs["NP-XPOL"]), np.nan, dtype=np.float32) for m in TF_MODEL_SPECS} if "NP-XPOL" in top64_dfs else {}

    t_all = time.time()
    for m_name, spec in TF_MODEL_SPECS.items():
        t_m = time.time()
        rmode = spec["rev_mode"]
        net, tok = load_v55_checkpoint_auto(m_name, spec)
        net = net.to(device).eval()
        max_len_tf = int(net.max_len)  # FULL 64 tokens (fixes 36-token truncation!)

        # Tokenize every unique canonical SMILES once across all splits
        tok_cache = {}
        for df in top64_dfs.values():
            for smi in df["can_smi"].unique().tolist():
                if smi not in tok_cache:
                    tok_cache[smi] = tok.encode_canonical_smiles_for_model(str(smi), rev_mode=rmode, max_len=max_len_tf)
        n_ok_tok = sum(1 for v in tok_cache.values() if v is not None)
        print(f"    -> [{m_name}] Tokenized {n_ok_tok:,}/{len(tok_cache):,} unique SMILES ({100*n_ok_tok/max(len(tok_cache),1):.2f}%) @ max_len={max_len_tf}")

        with torch.no_grad():
            for sp, df in top64_dfs.items():
                t_sp = time.time()
                mviews = split_views[sp]
                n_scored = 0
                out_arr = raw_tf[sp][m_name]
                pack_only_arr = raw_tf_xpol_pack_only.get(m_name) if sp == "NP-XPOL" else None

                for m_pos, grp_idx in df.groupby("mol_pos", sort=True).groups.items():
                    mv = mviews.get(int(m_pos))
                    if mv is None:
                        continue
                    packed_rows, indiv_rows = mv
                    idx_arr = np.asarray(grp_idx, dtype=np.int64)
                    smis_m  = df.loc[idx_arr, "can_smi"].tolist()

                    valid_pos, valid_seqs = [], []
                    for loc_j, smi in enumerate(smis_m):
                        ids = tok_cache.get(smi)
                        if ids is not None:
                            valid_pos.append(idx_arr[loc_j])
                            valid_seqs.append(ids)
                    if not valid_seqs:
                        continue

                    # 1. Primary (or XPOL-packed) view
                    s7, pr, rmz, io, ce = _pack_rows_to_view(spec_dict, packed_rows, CFG["MAX_PEAKS"])
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        enc_p = net.encode_spectra(
                            s7.unsqueeze(0).to(device), pr.unsqueeze(0).to(device),
                            rmz.unsqueeze(0).to(device), io.unsqueeze(0).to(device), ce.unsqueeze(0).to(device),
                        )
                        lp_pack = net.sequence_logprob_from_memory(enc_p, valid_seqs, len_alpha=CFG["BEAM_LEN_ALPHA"])

                    if pack_only_arr is not None:
                        pack_only_arr[valid_pos] = lp_pack

                    # 2. Multi-Spectrum Individual Views (NP-XPOL only: 50% packed + 50% mean indiv)
                    if indiv_rows:
                        indiv_lps = []
                        for r_idx in indiv_rows:
                            s7i, pri, rmzi, ioi, cei = _pack_rows_to_view(spec_dict, [r_idx], CFG["MAX_PEAKS"])
                            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                                enc_i = net.encode_spectra(
                                    s7i.unsqueeze(0).to(device), pri.unsqueeze(0).to(device),
                                    rmzi.unsqueeze(0).to(device), ioi.unsqueeze(0).to(device), cei.unsqueeze(0).to(device),
                                )
                                indiv_lps.append(net.sequence_logprob_from_memory(enc_i, valid_seqs, len_alpha=CFG["BEAM_LEN_ALPHA"]))
                        w_pk = float(CFG["TF_PACK_WEIGHT"])
                        lp_final = w_pk * lp_pack + (1.0 - w_pk) * np.mean(np.stack(indiv_lps, axis=0), axis=0)
                    else:
                        lp_final = lp_pack

                    out_arr[valid_pos] = lp_final
                    n_scored += len(valid_pos)

                cov_pct = 100.0 * n_scored / max(len(df), 1)
                print(f"    -> [{m_name} | {sp:<8}] {n_scored:,}/{len(df):,} pairs ({cov_pct:.2f}% cov) in {time.time()-t_sp:.1f}s")

        del net, tok, tok_cache
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"[STAGE A3 COMPLETE] 2-Way SMILES TF finished across all splits in {time.time()-t_all:.1f}s.")
    return raw_tf, raw_tf_xpol_pack_only


def attach_tf_features(df, raw_tf_for_split):
    """Computes within-molecule z-scored, gap, min-agreement & log-softmax TF features."""
    out = df.copy()
    M = len(out)
    tf_models = list(TF_MODEL_SPECS.keys())
    weights   = {m: float(TF_MODEL_SPECS[m]["tf_weight"]) for m in tf_models}

    for m in tf_models:
        out[f"tf_raw_{m}"] = raw_tf_for_split[m].astype(np.float32)

    has_tf   = np.zeros(M, dtype=np.float32)
    tf_z_w   = np.full(M, -4.0, dtype=np.float32)
    tf_z_min = np.full(M, -4.0, dtype=np.float32)
    tf_z_fwd = np.full(M, -4.0, dtype=np.float32)
    tf_z_rev = np.full(M, -4.0, dtype=np.float32)
    tf_gap_w = np.full(M, -6.0, dtype=np.float32)
    tf_lse_w = np.full(M, math.log(1e-5), dtype=np.float32)

    for _, grp_idx in out.groupby("mol_pos", sort=False).groups.items():
        idx_arr = np.asarray(grp_idx, dtype=np.int64)
        z_by_m, p_by_m, gap_by_m = {}, {}, {}

        any_valid = np.zeros(len(idx_arr), dtype=bool)
        for m in tf_models:
            vals = raw_tf_for_split[m][idx_arr]
            fin  = np.isfinite(vals)
            any_valid |= fin
            if int(fin.sum()) < 2:
                continue
            v_fin = vals[fin].astype(np.float64)
            mu, sd = float(v_fin.mean()), float(v_fin.std()) + 1e-5
            mx_v   = float(v_fin.max())
            ex_sum = float(np.sum(np.exp(v_fin - mx_v))) + 1e-12

            filled = np.where(fin, vals.astype(np.float64), mu - 2.0 * sd)
            z_by_m[m]   = np.clip((filled - mu) / sd, -4.0, 4.0)
            gap_by_m[m] = np.clip(filled - mx_v, -6.0, 0.0)
            p_arr       = np.zeros(len(idx_arr), dtype=np.float64)
            p_arr[fin]  = np.exp(v_fin - mx_v) / ex_sum
            p_by_m[m]   = p_arr

        if not z_by_m:
            continue
        w_tot = sum(weights[m] for m in z_by_m)
        z_c   = sum(weights[m] * z_by_m[m]   for m in z_by_m) / w_tot
        p_c   = sum(weights[m] * p_by_m[m]   for m in z_by_m) / w_tot
        g_c   = sum(weights[m] * gap_by_m[m] for m in z_by_m) / w_tot
        z_mn  = np.min(np.stack(list(z_by_m.values()), axis=0), axis=0)

        has_tf[idx_arr]   = any_valid.astype(np.float32)
        tf_z_w[idx_arr]   = z_c.astype(np.float32)
        tf_z_min[idx_arr] = z_mn.astype(np.float32)
        tf_gap_w[idx_arr] = g_c.astype(np.float32)
        tf_lse_w[idx_arr] = np.log(p_c + 1e-5).astype(np.float32)
        if "SMI_FWD" in z_by_m:
            tf_z_fwd[idx_arr] = z_by_m["SMI_FWD"].astype(np.float32)
        if "SMI_REV" in z_by_m:
            tf_z_rev[idx_arr] = z_by_m["SMI_REV"].astype(np.float32)

    out["has_tf"]   = has_tf
    out["tf_z_w"]   = tf_z_w
    out["tf_z_min"] = tf_z_min
    out["tf_z_fwd"] = tf_z_fwd
    out["tf_z_rev"] = tf_z_rev
    out["tf_gap_w"] = tf_gap_w
    out["tf_lse_w"] = tf_lse_w
    return out


# ==============================================================================
# [5/7] EVALUATION, PROVENANCE BREAKDOWN & HYBRID MONOTONIC R8 SUITE
# ==============================================================================
def eval_ranking(df, score_arr, n_total_mols, mol_subset=None):
    q_arr = df["mol_pos"].to_numpy(np.int32)
    t_arr = df["is_true"].to_numpy(np.int8)
    s_arr = np.asarray(score_arr, dtype=np.float64)

    if mol_subset is not None:
        sub_set = set(mol_subset)
        m_mask = np.array([q in sub_set for q in q_arr], dtype=bool)
        q_arr, t_arr, s_arr = q_arr[m_mask], t_arr[m_mask], s_arr[m_mask]
        n_denom = max(len(sub_set), 1)
    else:
        n_denom = max(int(n_total_mols), 1)

    max_q = max(int(q_arr.max()) + 1, int(n_total_mols)) if len(q_arr) else int(n_total_mols)
    true_idx = np.where(t_arr == 1)[0]
    if len(true_idx) == 0:
        return {"Pool%": 0.0, "Top-25%": 0.0, "Top-5%": 0.0, "Top-1%": 0.0, "MRR@25": 0.0, "#2-5": 0}

    t_sc = np.full(max_q, np.nan, dtype=np.float64)
    for ti in true_idx:
        qi = q_arr[ti]
        if np.isnan(t_sc[qi]) or s_arr[ti] > t_sc[qi]:
            t_sc[qi] = s_arr[ti]

    hit_q = np.where(~np.isnan(t_sc))[0]
    t_row = t_sc[q_arr]
    valid = (~np.isnan(t_row)) & (t_arr == 0)
    higher = np.bincount(q_arr[valid & (s_arr > t_row)], minlength=max_q)
    tied   = np.bincount(q_arr[valid & (s_arr == t_row)], minlength=max_q)
    ranks  = 1.0 + higher[hit_q] + 0.5 * tied[hit_q]

    return {
        "Pool%":   round(100.0 * len(hit_q) / n_denom, 2),
        "Top-25%": round(100.0 * float(np.sum(ranks <= 25.0)) / n_denom, 2),
        "Top-5%":  round(100.0 * float(np.sum(ranks <= 5.0))  / n_denom, 2),
        "Top-1%":  round(100.0 * float(np.sum(ranks <= 1.0))  / n_denom, 2),
        "MRR@25":  round(float(np.sum(np.where(ranks <= 25.0, 1.0 / ranks, 0.0)) / n_denom), 4),
        "#2-5":    int(np.sum((ranks >= 2.0) & (ranks <= 5.0))),
    }


def _z_norm_per_mol(scores, groups):
    s = pd.Series(np.asarray(scores, dtype=np.float64))
    g = pd.Series(groups)
    mu = s.groupby(g).transform("mean")
    sd = s.groupby(g).transform("std").fillna(1.0).replace(0.0, 1.0)
    return ((s - mu) / sd).to_numpy(dtype=np.float64)


def get_hybrid_feature_spec(use_tf=True):
    spec = [
        # 4-Encoder FP-4096 & Sub-Blocks
        ("fp_bll_unc_gap",   +1),
        ("fp_bll_unc_z",     +1),
        ("fp_bll_solo_gap",  +1),
        ("fp_bll_smi_gap",   +1),
        ("bll_r3_gap",       +1),
        ("bll_path_gap",     +1),
        ("bll_fcfp_gap",     +1),
        ("fp_cos_w_gap",     +1),
        ("ring_ll_gap",      +1),
        ("ac_l1_12_gap",     -1),
        # Mass Physics
        ("cauchy_pen_gap",   -1),
        ("cauchy_pen_z",     -1),
        # Hybrid Retrieval Provenance & Bio Priors
        ("in_ret",           +1),
        ("zone_a",           +1),
        ("is_curated",       +1),
        ("cur_count",        +1),
        ("b_coconut",        +1),
        ("log_pmid",         +1),
        # De Novo Beam Consensus
        ("in_denovo",        +1),
        ("is_both",          +1),
        ("w_votes",          +1),
        ("log_p_ens",        +1),
        ("rrf_w",            +1),
    ]
    if use_tf:
        spec.extend([
            ("tf_z_w",       +1),
            ("tf_z_min",     +1),
            ("tf_gap_w",     +1),
            ("tf_lse_w",     +1),
        ])
    return spec


def fit_sign_constrained_listnet(X, y, groups, signs, l2_reg=1.5):
    d = X.shape[1]
    pos_groups = []
    for _, idx in pd.Series(np.arange(len(y))).groupby(groups):
        arr = idx.to_numpy(np.int64)
        p_loc = np.where(y[arr] == 1)[0]
        if len(p_loc) > 0 and len(arr) >= 2:
            pos_groups.append((arr, p_loc[0]))
    if not pos_groups:
        return np.zeros(d, dtype=np.float64)

    bounds = [(0.0, None) if s > 0 else ((None, 0.0) if s < 0 else (None, None)) for s in signs]
    w0 = np.array([0.05 * s for s in signs], dtype=np.float64)

    def _loss_grad(w):
        loss = 0.5 * l2_reg * float(np.dot(w, w))
        grad = l2_reg * w.copy()
        n_g  = float(len(pos_groups))
        for arr, p_i in pos_groups:
            Xg = X[arr]
            sc = Xg @ w
            sc -= sc.max()
            ex = np.exp(sc)
            p  = ex / (ex.sum() + 1e-12)
            loss += -math.log(max(float(p[p_i]), 1e-12)) / n_g
            diff = p
            diff[p_i] -= 1.0
            grad += (Xg.T @ diff) / n_g
        return loss, grad

    res = minimize(_loss_grad, w0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 200})
    return res.x


def _fit_lgb_ranker(X_tr, y_tr, g_tr, signs):
    pos_mols = set(g_tr[y_tr == 1].tolist())
    keep = np.array([g in pos_mols for g in g_tr], dtype=bool)
    X_f, y_f, g_f = X_tr[keep], y_tr[keep], g_tr[keep]
    ord_f = np.argsort(g_f, kind="mergesort")
    X_f, y_f, g_f = X_f[ord_f], y_f[ord_f], g_f[ord_f]
    _, grp_cnts = np.unique(g_f, return_counts=True)

    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        lambdarank_truncation_level=25,
        n_estimators=140,
        learning_rate=0.045,
        num_leaves=7,
        max_depth=3,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        monotone_constraints=signs,
        random_state=SEED,
        verbose=-1,
        n_jobs=CFG["CPU_JOBS"],
    )
    ranker.fit(X_f, y_f, group=grp_cnts)
    return ranker


def fit_hybrid_suite(df_val, use_tf=True):
    spec = get_hybrid_feature_spec(use_tf=use_tf)
    feat_cols = [c for c, _ in spec]
    signs     = [s for _, s in spec]

    X_val = np.nan_to_num(df_val[feat_cols].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y_val = df_val["is_true"].to_numpy(np.int32)
    g_val = df_val["mol_pos"].to_numpy(np.int32)

    uniq_mols = np.unique(g_val)
    kf = KFold(n_splits=CFG["N_FOLDS"], shuffle=True, random_state=SEED)
    oof_ln  = np.zeros(len(df_val), dtype=np.float64)
    oof_lgb = np.zeros(len(df_val), dtype=np.float64)

    for tr_mi, va_mi in kf.split(uniq_mols):
        tr_set = set(uniq_mols[tr_mi].tolist())
        tr_m = np.array([g in tr_set for g in g_val], dtype=bool)
        va_m = ~tr_m

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_val[tr_m])
        X_va = scaler.transform(X_val[va_m])

        w_ln = fit_sign_constrained_listnet(X_tr, y_val[tr_m], g_val[tr_m], signs, l2_reg=CFG["LISTNET_L2"])
        oof_ln[va_m] = X_va @ w_ln

        if _HAS_LGB:
            rk = _fit_lgb_ranker(X_tr, y_val[tr_m], g_val[tr_m], signs)
            oof_lgb[va_m] = rk.predict(X_va)

    scaler_full = StandardScaler()
    X_full = scaler_full.fit_transform(X_val)
    w_ln_full = fit_sign_constrained_listnet(X_full, y_val, g_val, signs, l2_reg=CFG["LISTNET_L2"])
    lgb_full  = _fit_lgb_ranker(X_full, y_val, g_val, signs) if _HAS_LGB else None

    pack = {
        "use_tf": use_tf,
        "feat_cols": feat_cols,
        "signs": signs,
        "scaler": scaler_full,
        "ln_w": w_ln_full,
        "lgb": lgb_full,
        "blend_ln_w": 0.20,
        "blend_lgb_w": 0.80,
    }
    return pack, oof_ln, oof_lgb


def score_pack_on_df(pack, df):
    X  = np.nan_to_num(df[pack["feat_cols"]].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    Xs = pack["scaler"].transform(X)
    g  = df["mol_pos"].to_numpy(np.int32)
    s_ln  = Xs @ pack["ln_w"]
    s_lgb = pack["lgb"].predict(Xs) if pack.get("lgb") is not None else None
    if s_lgb is None:
        return s_ln, None, s_ln, s_ln
    s_b4060 = 0.40 * _z_norm_per_mol(s_ln, g) + 0.60 * _z_norm_per_mol(s_lgb, g)
    s_b2080 = 0.20 * _z_norm_per_mol(s_ln, g) + 0.80 * _z_norm_per_mol(s_lgb, g)
    return s_ln, s_lgb, s_b4060, s_b2080


# ==============================================================================
# [6/7] MAIN MILESTONE 2 EXECUTION
# ==============================================================================
def main():
    t0 = time.time()
    m1_files = discover_m1_top64_parquets()
    print(f"[DISCOVERED MILESTONE-1 SHORTLISTS] {m1_files}")
    if not m1_files:
        raise FileNotFoundError(
            "No `hybrid_top64_*.parquet` files found! Attach your Milestone 1 output folder."
        )

    train_pq = find_file_walk(
        [
            CFG["TRAIN_PARQUET_PATH"],
            "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet",
            "/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/train.parquet",
        ],
        "train.parquet",
    )
    assert train_pq, "Could not locate competition `train.parquet`!"

    # Load Milestone 1 Top-64 Parquet files & collect exact target `true_ik14` set
    top64_dfs = {}
    n_mols_by_split = {}
    needed_ik14 = set()
    for sp in CFG["SPLITS"]:
        if sp not in m1_files:
            continue
        df = pd.read_parquet(m1_files[sp])
        top64_dfs[sp] = df
        n_mols = int(df["mol_pos"].max()) + 1
        n_mols_by_split[sp] = n_mols
        needed_ik14.update(df["true_ik14"].astype(str).unique().tolist())
        print(f"  [LOADED {sp:<8}] Rows={len(df):,} | Mols={n_mols:,} | PoolHits={int(df['is_true'].sum()):,}/{n_mols:,}")

    # Load matching spectra from `train.parquet`
    spec_dict = load_target_spectra_tensors(train_pq, needed_ik14)

    # Run GPU 2-Way SMILES TF Cross-Scoring (`SMI_FWD` + `SMI_REV`, full `max_len=64`)
    raw_tf, raw_tf_xpol_pack_only = run_2way_smiles_tf_on_splits(top64_dfs, spec_dict)

    # Attach TF features & export `hybrid_top64_tf_{split}.parquet` for Milestones 3 & 4
    tf_dfs = {}
    for sp, df in top64_dfs.items():
        df_tf = attach_tf_features(df, raw_tf[sp])
        tf_dfs[sp] = df_tf
        out_pq = os.path.join(CFG["OUT_DIR"], f"hybrid_top64_tf_{sp}.parquet")
        df_tf.to_parquet(out_pq, index=False)
        print(f"  [EXPORTED] {out_pq} ({len(df_tf):,} rows, {os.path.getsize(out_pq)/1e6:.2f} MB)")

    # Quick ablation check on NP-XPOL: Packed-Only TF vs Multi-Spectrum (50% Packed + 50% Indiv) TF
    if "NP-XPOL" in tf_dfs and raw_tf_xpol_pack_only:
        df_x_pk = attach_tf_features(top64_dfs["NP-XPOL"], raw_tf_xpol_pack_only)
        m_pk = eval_ranking(df_x_pk, df_x_pk["tf_z_w"].to_numpy(np.float64), n_mols_by_split["NP-XPOL"])
        m_ms = eval_ranking(tf_dfs["NP-XPOL"], tf_dfs["NP-XPOL"]["tf_z_w"].to_numpy(np.float64), n_mols_by_split["NP-XPOL"])
        print(f"\n[NP-XPOL PURE 2-WAY TF CHECK] Packed-Only MRR@25={m_pk['MRR@25']:.4f} (T1 {m_pk['Top-1%']}%) "
              f"vs Multi-Spec (50/50) MRR@25={m_ms['MRR@25']:.4f} (T1 {m_ms['Top-1%']}%)")

    # Train both No-TF and +2Way-SMILES-TF Hybrid R8 Suites strictly 5-fold OOF on VAL
    assert "VAL" in tf_dfs, "VAL split required to fit Hybrid R8 meta-ranker!"
    print(f"\n{'='*108}")
    print("[STAGE B TRAINING] Fitting Hybrid Monotonic R8 (No-TF vs +2Way-SMILES-TF) 5-Fold OOF on VAL")
    print(f"{'='*108}")

    pack_notf, oof_ln_notf, oof_lgb_notf = fit_hybrid_suite(tf_dfs["VAL"], use_tf=False)
    pack_tf,   oof_ln_tf,   oof_lgb_tf   = fit_hybrid_suite(tf_dfs["VAL"], use_tf=True)

    print("\n[LEARNED +2WAY-TF HYBRID LISTNET WEIGHTS (Zero Inverted Signs)]")
    for fn, wv in sorted(zip(pack_tf["feat_cols"], pack_tf["ln_w"]), key=lambda x: -abs(x[1]))[:14]:
        print(f"  {fn:18s}: {wv:+.4f}")

    if pack_tf.get("lgb") is not None:
        gains = pack_tf["lgb"].booster_.feature_importance(importance_type="gain")
        tot_g = float(gains.sum()) + 1e-12
        tf_gain_pct = sum(100.0 * gv / tot_g for fn, gv in zip(pack_tf["feat_cols"], gains) if fn.startswith("tf_"))
        print(f"\n[LEARNED +2WAY-TF HYBRID MONOTONIC LGB GAIN IMPORTANCES] (2-Way SMILES TF Total = {tf_gain_pct:.1f}%)")
        for fn, gv in sorted(zip(pack_tf["feat_cols"], gains), key=lambda x: -x[1])[:12]:
            print(f"  {fn:18s}: {100.0*gv/tot_g:5.2f}%")

    # Full Milestone-2 Showdown across VAL, NP-1SPEC, NP-XPOL
    summary = {}
    for sp, df_sp in tf_dfs.items():
        N = n_mols_by_split[sp]
        g_sp = df_sp["mol_pos"].to_numpy(np.int32)

        if sp == "VAL":
            notf_lgb = oof_lgb_notf if _HAS_LGB else oof_ln_notf
            notf_b40 = 0.40 * _z_norm_per_mol(oof_ln_notf, g_sp) + 0.60 * _z_norm_per_mol(notf_lgb, g_sp)
            tf_ln    = oof_ln_tf
            tf_lgb   = oof_lgb_tf if _HAS_LGB else oof_ln_tf
            tf_b40   = 0.40 * _z_norm_per_mol(tf_ln, g_sp) + 0.60 * _z_norm_per_mol(tf_lgb, g_sp)
            tf_b20   = 0.20 * _z_norm_per_mol(tf_ln, g_sp) + 0.80 * _z_norm_per_mol(tf_lgb, g_sp)
        else:
            _, notf_lgb, notf_b40, _ = score_pack_on_df(pack_notf, df_sp)
            tf_ln, tf_lgb, tf_b40, tf_b20 = score_pack_on_df(pack_tf, df_sp)

        rows = [
            {"Stage": "0. M1 Coarse Hybrid (No TF, No ML)",     **eval_ranking(df_sp, df_sp["coarse_hybrid_sc"].to_numpy(np.float64), N)},
            {"Stage": "1. Pure 2-Way SMILES TF Only (tf_z_w)",  **eval_ranking(df_sp, df_sp["tf_z_w"].to_numpy(np.float64), N)},
            {"Stage": "2. M1 Hybrid LGB (No-TF Baseline)",      **eval_ranking(df_sp, notf_lgb, N)},
            {"Stage": "3. M2 Hybrid ListNet (+2Way TF)",        **eval_ranking(df_sp, tf_ln, N)},
            {"Stage": "4. M2 Hybrid Monotonic LGB (+2Way TF)",  **eval_ranking(df_sp, tf_lgb, N)},
            {"Stage": "5. M2 Hybrid Blend 0.4LN+0.6LGB (+TF)",  **eval_ranking(df_sp, tf_b40, N)},
            {"Stage": "6. M2 Hybrid Blend 0.2LN+0.8LGB (+TF)★", **eval_ranking(df_sp, tf_b20, N)},
        ]
        summary[sp] = rows
        print(f"\n{'='*108}")
        print(f"[MILESTONE 2 SHOWDOWN | {sp} (N={N:,}) — Path-2 Hybrid + 2-Way SMILES TF]")
        print(f"{'='*108}")
        print(pd.DataFrame(rows).to_string(index=False))

        # Class-3 Novel Molecule Safety Audit on VAL
        if sp == "VAL":
            t_rows = df_sp[df_sp["is_true"] == 1]
            mols_both    = t_rows.loc[t_rows["is_both"] == 1, "mol_pos"].unique().tolist()
            mols_retonly = t_rows.loc[(t_rows["in_ret"] == 1) & (t_rows["in_denovo"] == 0), "mol_pos"].unique().tolist()
            mols_dnonly  = t_rows.loc[(t_rows["in_ret"] == 0) & (t_rows["in_denovo"] == 1), "mol_pos"].unique().tolist()

            print("\n[CLASS-2 vs CLASS-3 SAFETY AUDIT ON VAL (In-Pool Subsets, Conditioned on Top-64 Hits)]")
            sub_rows = []
            for label, m_sub in [
                (f"Both Ret & DeNovo (n={len(mols_both)})",         mols_both),
                (f"RetOnly [Class 2] (n={len(mols_retonly)})",      mols_retonly),
                (f"DeNovoOnly [Class 3 Proxy] (n={len(mols_dnonly)})", mols_dnonly),
            ]:
                if not m_sub:
                    continue
                r_notf = eval_ranking(df_sp, notf_lgb, N, mol_subset=m_sub)
                r_tf   = eval_ranking(df_sp, tf_b20,   N, mol_subset=m_sub)
                sub_rows.append({
                    "Subset": label,
                    "NoTF_LGB_MRR": r_notf["MRR@25"], "NoTF_T1%": r_notf["Top-1%"],
                    "M2_+TF_MRR":   r_tf["MRR@25"],   "M2_+TF_T1%": r_tf["Top-1%"],
                    "Delta_MRR":    round(r_tf["MRR@25"] - r_notf["MRR@25"], 4),
                })
            print(pd.DataFrame(sub_rows).to_string(index=False))

    # Save production Path-2 Hybrid Reranker Bundle!
    bundle_path = os.path.join(CFG["OUT_DIR"], "reranker_hybrid_path2_v1.pkl")
    with open(bundle_path, "wb") as f:
        pickle.dump({
            "version": "path2_hybrid_v1",
            "tf_models": list(TF_MODEL_SPECS.keys()),
            "tf_weights": {m: s["tf_weight"] for m, s in TF_MODEL_SPECS.items()},
            "tf": pack_tf,
            "notf": pack_notf,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)

    sum_path = os.path.join(CFG["OUT_DIR"], "m2_hybrid_reranker_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*108}")
    print(f"[MILESTONE 2 COMPLETE in {(time.time()-t0)/60:.2f} min]")
    print(f"  • Production Hybrid Bundle : {bundle_path} ({os.path.getsize(bundle_path)/1e3:.1f} KB)")
    print(f"  • TF-Scored Top-64 Parquets: {CFG['OUT_DIR']}/hybrid_top64_tf_*.parquet")
    print("=" * 108)


if __name__ == "__main__":
    main()
