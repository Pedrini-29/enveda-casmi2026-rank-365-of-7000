# %% [code]
#!/usr/bin/env python3
"""
Pure-Prediction Redesign (v5.6-Turbo BPE-SELFIES Reversed — Fresh 4th Independent Encoder):
  5-Layer Cross-Polarity Shared-2D-Pairwise Peak-Graph Encoder (76 Peaks / 80 Tensor-Core Tokens)
  + 4,096-Bit Multi-Radius/Pharmacophore/Path Fingerprint & 46-Class Discrete Structural Heads
  + Right-to-Left Token-Reversed Compositional BPE-SELFIES (V=1,024, index_safe_v1)
  + Order-Invariant 1D [V] Commutative Physics (Lossless Overshoot Lower Bound + Ridge H-Mass)
  + Running Mass/Atom/Ring/Branch-Countdown & Dynamic Residual-Peak Spotlight Decoder
  + Clean Lossless Overshoot-Only Reversed Constrained Beam Search (100% Valid SELFIES)
  + Bug-Free Stage-2 Listwise Exact-Mass Isomer DPO (1 Pos vs. K=4 Hard Negs) & Listwise FP InfoNCE

Fresh from-scratch counterpart to `10_02_bpe_selfies_v3.py` (v5.6-Turbo Forward BPE-SELFIES):
  1. 100% Fresh Model + Zero-Leakage Split Parity: Trains completely from scratch with NO forward
     checkpoint warm-start (`MODEL_SEED = 3042`) while locking `SPLIT_SEED = 42` for exact leak-free
     `inchikey14` TRAIN / VAL / NP-PROXY parity with SMILES-Fwd, SMILES-Rev, and SELFIES-Fwd.
     Yields a 4th independent, decorrelated 5-layer 4,096-bit FP & 46-class structural encoder.
  2. Token-Order Reversed Compositional BPE-SELFIES: Encodes every canonical & randomized SELFIES
     with `index_safe_v1` (V=1,024, where >99.5% of token boundaries have closed index state), then
     reverses token order `[BOS] + ids[::-1] + [EOS]`. Decoding reverses emitted tokens back to
     forward order before `sf.decoder(...)`, guaranteeing 100.0% chemical validity.
  3. Order-Invariant 1D [V] Commutative Physics (Zero Forward FSM Bugs & Zero Loop Overhead):
     Instead of running left-to-right `pending_idx` backwards on reversed tokens, derives exact
     lossless 1D lower-bound mass (`min` over empirically observed index states), occurrence-weighted
     heavy/element/ring/branch counts, bag-of-tokens Ridge expected mass, and a clean start-operator
     EOS guard (`~tok_starts_with_op[cur_tok]`) so forward SELFIES never starts with `[Ring*]`/`[Branch*]`.

Required Kaggle Script Settings & Attachments:
  1. Accelerator      : GPU T4 (or P100)
  2. Internet         : ON (for `pip install rdkit selfies tokenizers`, or attach offline wheels)
  3. Competition Data : enveda-CASMI26-molecule-id-mass-spectra (`train.parquet`)
  4. Optional Vocab   : Set `CFG["SELFIES_VOCAB_PATH"]` to mount Forward's `selfies_bpe_v5_6_comp1024.json`
                        for guaranteed byte-identical vocab IDs, or leave `None` to fit the same leak-free
                        `V=1,024` `index_safe_v1` tokenizer on TRAIN unique molecules (~10s).
"""

# ==============================================================================
# [0/9] DEPENDENCIES, HARDWARE SETUP & GLOBAL CONFIGURATION (v5.5 SELFIES FWD)
# ==============================================================================
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import re
import gc
import sys
import copy
import glob
import json
import math
import time
import random
import warnings
import subprocess
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor


def _ensure_package(import_name, pip_name=None, wheel_glob=None):
    try:
        return __import__(import_name)
    except ImportError:
        pkg = pip_name or import_name
        if wheel_glob:
            offline_whls = sorted(glob.glob(f"/kaggle/input/**/{wheel_glob}", recursive=True))
            if offline_whls:
                py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
                matches = [w for w in offline_whls if py_tag in os.path.basename(w)]
                whl = matches[0] if matches else offline_whls[0]
                print(f"[PKG] Installing offline wheel for {pkg}: {whl}")
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", whl])
                return __import__(import_name)
        print(f"[PKG] Installing {pkg} via pip...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
        return __import__(import_name)


rdkit = _ensure_package("rdkit", "rdkit", "rdkit*.whl")
sf = _ensure_package("selfies", "selfies", "selfies*.whl")
_ensure_package("tokenizers", "tokenizers", "tokenizers*.whl")

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from tokenizers import Tokenizer, models, trainers, pre_tokenizers

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import Descriptors, MACCSkeys, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey
try:
    from rdkit.Chem import rdFingerprintGenerator
    _HAS_FP_GEN = True
except Exception:
    from rdkit.Chem import AllChem
    _HAS_FP_GEN = False

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

# Separate SPLIT_SEED (locked to 42 for 100% leak-free parity with SMILES Fwd/Rev & SELFIES Fwd)
# from MODEL_SEED (3042 for a 4th independent 5-layer encoder & reversed SELFIES decoder!)
SPLIT_SEED = 42
MODEL_SEED = 3042

random.seed(MODEL_SEED)
np.random.seed(MODEL_SEED)
torch.manual_seed(MODEL_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(MODEL_SEED)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("=" * 108)
print(
    f"[SYSTEM] v5.6-Turbo BPE-SELFIES REVERSED (Fresh Seed=3042 + V=1024 + 1D-Physics + BS=384) | Device: {device} | "
    f"RDKit: {rdkit.__version__} | SELFIES: {getattr(sf, '__version__', 'installed')} | FP Gen: {_HAS_FP_GEN}"
)
if device.type == "cuda":
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    cap = torch.cuda.get_device_capability()
    print(f"[SYSTEM] GPU: {torch.cuda.get_device_name(0)} (SM {cap[0]}.{cap[1]}, {vram_gb:.1f} GB VRAM)")
print(f"[SYSTEM] Seeds: SPLIT_SEED={SPLIT_SEED} (leak-free split parity) | MODEL_SEED={MODEL_SEED} (fresh 4th encoder, NO warm-start)")
print("=" * 108)


# Discrete structural classification head specification: (name, num_classes) -> total 46 logits
STRUCT_CLS_SPECS = [
    ("rings",      8),   # 0..7+
    ("arom_rings", 6),   # 0..5+
    ("n_N",        8),   # 0..7+
    ("n_O",       12),   # 0..11+
    ("n_S",        4),   # 0..3+
    ("n_hal",      6),   # F+Cl+Br+I: 0..5+
    ("has_P",      2),   # 0/1
]
STRUCT_CLS_TOTAL = sum(c for _, c in STRUCT_CLS_SPECS)


CFG = {
    # Paths
    "TRAIN_PARQUET_PATH": "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet",
    # Leave None to train the leak-free V=1024 index_safe_v1 BPE vocab on TRAIN unique inchikey14 (~10s),
    # OR point to Forward's saved `selfies_bpe_v5_6_comp1024.json` for guaranteed identical token IDs.
    "SELFIES_VOCAB_PATH": None,
    "SAVED_SELFIES_VOCAB_PATH": "selfies_bpe_v5_6_comp1024_rev.json",
    "STAGE1_CKPT_PATH": "best_v5_6_turbo_selfies_rev_stage1_ema.pt",
    "FINAL_CKPT_PATH": "best_v5_6_turbo_selfies_rev_final_listdpo.pt",

    # Fresh from-scratch training (NO forward checkpoint warm-start!)
    "REVERSE_TOKENS": True,
    "RUN_STAGE1": True,                 # Set False + RESUME_STAGE1_CKPT only to resume Stage-2 DPO of THIS reversed model
    "RESUME_STAGE1_CKPT": None,

    # Quick-test toggle (set True for a ~4-min end-to-end verification on 15% of unique molecules)
    "FAST_DEV_RUN": False,
    "DEV_MOL_FRAC": 0.15,

    # Leak-free split settings (exact SPLIT_SEED=42 parity with v5.5 SMILES Forward & Reversed)
    "SPLIT_SEED": SPLIT_SEED,
    "MODEL_SEED": MODEL_SEED,
    "VAL_SIZE": 0.10,
    "HOLD_OUT_NP_SOURCE": "enveda-np-examples",

    # v5.6 Compositional Index-Safe BPE-SELFIES Tokenizer (trained strictly on TRAIN unique mols)
    "BPE_VOCAB_SIZE": 1024,             # Matches APE-SMILES granularity (~1,119), cuts over-merged macro-tokens & 2x faster softmax!
    "BPE_MIN_FREQ": 50,
    "BPE_PRETOK_MODE": "index_safe_v1", # Isolates [Ring1/2/3]+idx & [Branch2/3]+idx; blocks dangling [C][Branch1]
    "BOS_IDX": 0,
    "PAD_IDX": 1,
    "EOS_IDX": 2,
    "UNK_IDX": 3,
    "MAX_SELFIES_LEN": 72,              # Wide cap for V=1024 heavy natural products
    "MAX_GEN_LEN": 44,                  # Generous beam generation cap for V=1024 Kekulized natural products

    # 76-Peak Cross-Polarity Raw-Dalton Features (1 meta + 76 peaks + 3 regs = 80 Tensor-Core tokens!)
    "MAX_PRECURSOR_MZ": 3000.0,
    "CE_EV_SCALE": 200.0,
    "MAX_PEAKS": 76,
    "MIN_INTENSITY": 0.001,

    # Domain-Balanced Sampling + 4x Randomized SELFIES Traversal Augmentation (anti-overfitting!)
    "SAMPLING_MODE": "domain_balanced",
    "EXP_SQRT_MAX_REPEATS": 4,
    "ENVEDA180_MAX_REPEATS": 1,
    "RAND_SELFIES_PROB": 0.50,          # Up from 0.35 -> suppresses Kekule-phase & canonical memorization!
    "NUM_RAND_VARIANTS": 4,             # Up from 2 -> 4 diverse graph traversals per unique train molecule

    # Cross-Polarity & Multi-CE Packing (1-3 spectra of same inchikey14 packed into 76 peaks on GPU!)
    "MULTI_SPEC_PACK_2_PROB": 0.22,
    "MULTI_SPEC_PACK_3_PROB": 0.18,
    "AUG_MZ_STD_DA": 0.0015,
    "AUG_INT_JITTER": 0.15,
    "AUG_WEAK_PEAK_DROP": 0.08,
    "COOLDOWN_AUG_SCALE": 0.50,

    # 4,096-Bit Multi-Radius + Pharmacophore + Path FP & 46-Class Discrete Struct Heads
    "MORGAN_R2_BITS": 2048,
    "MORGAN_R3_BITS": 1024,
    "FCFP_R2_BITS": 512,
    "RDKIT_PATH_BITS": 345,
    "MACCS_BITS": 167,
    "ATOM_COUNT_DIM": 12,
    "STRUCT_CLS_DIM": STRUCT_CLS_TOTAL,
    "FP_BCE_WEIGHT": 0.80,
    "FP_COS_WEIGHT": 0.25,
    "ATOM_LOSS_WEIGHT": 0.08,
    "STRUCT_CLS_WEIGHT": 0.08,
    "PREFIX_NOISE_STD": 0.04,
    "PREFIX_DROP_PROB": 0.10,

    # v5.6 Architecture: 5-Layer Cross-Polarity 2D Encoder + 4-Layer Regularized MCT Decoder
    "D_MODEL": 512,
    "N_HEADS": 8,
    "ENC_LAYERS": 5,
    "DEC_LAYERS": 4,
    "FFN_DIM": 1536,
    "ENC_DROPOUT": 0.10,                # Preserves ~0.80+ 5L encoder FP Cosine
    "DEC_DROPOUT": 0.15,                # Regularizes decoder to close v5.5b's +0.81 train/val gap
    "MASS_FREQS": 32,
    "PAIR_FREQS": 14,
    "PAIR_HIDDEN": 24,
    "COUNTDOWN_FREQS": 24,
    "SPOT_FREQS": 8,
    "SPOT_HIDDEN": 24,
    "COUNTDOWN_NOISE_DA": 0.003,

    # Stage 1: Fast 2-Phase MLE Training (20 Main + 2 Cooldown = 22 ep) + QK-Norm + EMA
    "BATCH_SIZE": 384,                  # Enabled by 5x smaller shared 2D bias (~989 steps/ep, saturates T4 Tensor Cores!)
    "MAIN_EPOCHS": 20,
    "COOLDOWN_EPOCHS": 2,
    "MAX_LR": 7e-4,                     # Scaled cleanly for BS=384 with QK-Norm + softcapped biases
    "WARMUP_PCT": 0.10,
    "ADAM_BETA2": 0.95,
    "COOLDOWN_LR": 4.5e-5,
    "WEIGHT_DECAY": 1.2e-2,
    "SPIKE_ROLLBACK_DELTA": 0.15,
    "SPIKE_ROLLBACK_LR_MULT": 0.60,
    "MAX_ROLLBACKS": 3,
    "MIN_GRAD_SCALER_SCALE": 16.0,
    "LABEL_SMOOTHING": 0.03,
    "FIRST_TOK_WEIGHT_MAIN": 0.00,
    "FIRST_TOK_WEIGHT_COOLDOWN": 0.35,
    "EMA_DECAY": 0.9985,                # Matched per-epoch smoothing half-life for BS=384
    "EMA_START_EPOCH": 3,
    "GRAD_CLIP": 1.0,
    "LOG_INTERVAL": 100,

    # Clean Lossless Overshoot-Only Constrained Beam Search (SELFIES pending_idx==0 + bond-aware physics)
    "CONSTRAINED_BEAM": True,
    "BEAM_OVERSHOOT_TOL_DA": 0.05,
    "BEAM_OVERSHOOT_PPM": 50.0,
    "BEAM_EOS_TOL_DA": 0.018,
    "BEAM_EOS_TOL_PPM": 18.0,
    "BEAM_EOS_SOFT_PENALTY": 0.0,

    # Stage 2: Bug-Free Listwise Exact-Mass Isomer DPO (1 Pos vs. K=4 Hard Negs) + FP InfoNCE
    "RUN_STAGE2_DPO": True,
    "DPO_HARVEST_MOLS": 20000,          # Fast ~14 min harvest @ Beam-48 with V=1024 (AvgNegs ~3.9/4)
    "DPO_HARVEST_BEAM": 48,
    "DPO_HARVEST_MB": 32,
    "DPO_K_NEG": 4,
    "DPO_NEG_MASS_TOL_DA": 0.025,
    "DPO_EPOCHS": 2,                    # Keeps best DPO epoch by VAL Beam-100 MRR@25
    "DPO_BATCH_SIZE": 64,
    "DPO_LR": 1.2e-5,
    "DPO_BETA": 2.0,
    "DPO_MLE_WEIGHT": 0.45,             # Slightly stronger canonical anchor to protect Pool-200 recall
    "DPO_FP_LIST_WEIGHT": 0.60,
    "DPO_FP_TAU": 4.0,
    "DPO_EMA_DECAY": 0.995,

    # Evaluation: Fast Periodic Beam-100 & Final Beam-200 + PPM-Cauchy + 4096-bit BernLL + Discrete Struct Rerank
    "VAL_BEAM_EVERY": 10,               # Evaluates at Ep 10, Ep 20 (end Main), and Ep 22 (end Cooldown)
    "VAL_BEAM_WIDTH": 100,
    "VAL_BEAM_MAX_MOLS": 512,
    "FINAL_BEAM_WIDTH": 200,
    "STAGE1_VAL_MAX_MOLS": 512,         # Fast Stage-1 sanity check; full 2,048 on Final Stage-2 benchmark!
    "FINAL_VAL_MAX_MOLS": 2048,
    "BEAM_MICRO_BATCH": 16,
    "BEAM_LEN_ALPHA": 0.60,

    # Reranking Hyperparameters
    "MASS_TOL_DA": 0.05,
    "CAUCHY_W_MASS": 1.10,
    "CAUCHY_SIGMA_MIN_DA": 0.0015,
    "CAUCHY_SIGMA_PPM": 5.0,
    "FP_COS_RERANK_WEIGHT": 0.60,
    "FP_BLL_RERANK_WEIGHT": 1.80,
    "STRUCT_LL_RERANK_WEIGHT": 0.15,
    "FP_COMPUTE_TOP_N": 60,
}

if CFG["FAST_DEV_RUN"]:
    CFG["MAIN_EPOCHS"] = 4
    CFG["COOLDOWN_EPOCHS"] = 1
    CFG["VAL_BEAM_EVERY"] = 4
    CFG["FINAL_VAL_MAX_MOLS"] = 256
    CFG["DPO_HARVEST_MOLS"] = 1000
    CFG["DPO_EPOCHS"] = 1
    CFG["BPE_MIN_FREQ"] = 15

CFG["FP_DIM"] = (
    CFG["MORGAN_R2_BITS"]
    + CFG["MORGAN_R3_BITS"]
    + CFG["FCFP_R2_BITS"]
    + CFG["RDKIT_PATH_BITS"]
    + CFG["MACCS_BITS"]
)
assert CFG["FP_DIM"] == 4096, f"Expected 4096 FP bits, got {CFG['FP_DIM']}"
CFG["TOTAL_EPOCHS"] = CFG["MAIN_EPOCHS"] + CFG["COOLDOWN_EPOCHS"]


# ==============================================================================
# [1/9] SYMBOL-SAFE BPE-SELFIES TOKENIZER (LEAK-FREE FIT, SAVE, LOAD, DECODE)
# ==============================================================================
_TOK_SF_SYM_RE    = re.compile(r'\[[^\]]+\]|\.')
_TOK_SF_BRANCH_RE = re.compile(r'^\[(?:[=/#\\]{0,2})Branch([123])(?:_\d+)?\]$')
_TOK_SF_RING_RE   = re.compile(r'^\[(?:Expl)?(?:[=/#\\]{0,2})Ring([123])\]$')


def split_selfies_index_safe_chunks(selfies_str):
    """
    Splits a SELFIES string into index-boundary-safe symbol lists before PUA-BPE:
      - Isolates [Ring1/2/3] + its k index symbols as one segment (e.g. [Ring1][=Branch1], [Ring2][Ring1][C])
      - Isolates [Branch2/3] + its k index symbols as one segment (prevents overloaded index digits from
        fusing into neighboring atom tokens like [C][O]!)
      - Starts a fresh segment at [Branch1] so dangling [C][Branch1] can never form, while compact
        1-atom functional groups ([=Branch1][C][=O], [Branch1][C][O], [Branch1][Ring1][C][#N]) merge cleanly.
    """
    syms = _TOK_SF_SYM_RE.findall(selfies_str)
    chunks = []
    cur = []
    i = 0
    n = len(syms)
    while i < n:
        s = syms[i]
        m_rg = _TOK_SF_RING_RE.match(s)
        if m_rg:
            if cur:
                chunks.append(cur)
                cur = []
            k = int(m_rg.group(1))
            chunks.append(syms[i : min(n, i + 1 + k)])
            i += 1 + k
            continue
        m_br = _TOK_SF_BRANCH_RE.match(s)
        if m_br:
            k = int(m_br.group(1))
            if cur:
                chunks.append(cur)
                cur = []
            if k == 1:
                cur = syms[i : min(n, i + 2)]
                i += 2
            else:
                chunks.append(syms[i : min(n, i + 1 + k)])
                i += 1 + k
            continue
        cur.append(s)
        i += 1
    if cur:
        chunks.append(cur)
    return chunks


class SelfiesBPETokenizer:
    """
    Symbol-safe & Index-Boundary-Safe Compositional BPE tokenizer for SELFIES.
    Maps each atomic SELFIES symbol ([C], [=N], [Branch1], [Ring1], ...) to a unique
    Unicode Private Use Area character (0xE000+) before running Rust WhitespaceSplit BPE.
    In `pretok_mode="index_safe_v1"`, segments are separated by spaces at [Ring*] and [Branch*]
    boundaries so BPE never splits overloaded index digits across unrelated atoms.
    """
    SPECIAL_TOKENS = ["<BOS>", "<PAD>", "<EOS>", "<UNK>"]
    BOS_IDX = 0
    PAD_IDX = 1
    EOS_IDX = 2
    UNK_IDX = 3

    def __init__(self, pretok_mode="index_safe_v1"):
        self.sym_to_char = {}
        self.char_to_sym = {}
        self.tokenizer = None
        self.pretok_mode = str(pretok_mode)

    @property
    def pad_token_id(self):
        return self.PAD_IDX

    @property
    def bos_token_id(self):
        return self.BOS_IDX

    @property
    def eos_token_id(self):
        return self.EOS_IDX

    @property
    def unk_token_id(self):
        return self.UNK_IDX

    def __len__(self):
        return self.tokenizer.get_vocab_size() if self.tokenizer is not None else 0

    def _map_syms_to_pua(self, syms, update_vocab=False):
        chars = []
        for sym in syms:
            ch = self.sym_to_char.get(sym)
            if ch is None:
                if update_vocab:
                    ch = chr(0xE000 + len(self.sym_to_char))
                    self.sym_to_char[sym] = ch
                    self.char_to_sym[ch] = sym
                else:
                    ch = "\uFFFD"
            chars.append(ch)
        return "".join(chars)

    def _selfies_to_pua(self, selfies_str, update_vocab=False):
        if self.pretok_mode == "index_safe_v1":
            chunks = split_selfies_index_safe_chunks(selfies_str)
            return " ".join(self._map_syms_to_pua(c, update_vocab=update_vocab) for c in chunks)
        return self._map_syms_to_pua(sf.split_selfies(selfies_str), update_vocab=update_vocab)

    def fit(self, selfies_list, vocab_size=1024, min_frequency=50, pretok_mode="index_safe_v1", verbose=True):
        """Fits compositional BPE strictly on TRAIN unique SELFIES strings (zero leakage!)."""
        t0 = time.time()
        self.pretok_mode = str(pretok_mode)
        self.sym_to_char = {}
        self.char_to_sym = {}

        pua_corpus = [self._selfies_to_pua(s, update_vocab=True) for s in selfies_list]
        base_n = len(self.sym_to_char)

        self.tokenizer = Tokenizer(models.BPE(unk_token="<UNK>"))
        self.tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        trainer = trainers.BpeTrainer(
            vocab_size=int(vocab_size),
            min_frequency=int(min_frequency),
            special_tokens=self.SPECIAL_TOKENS,
            initial_alphabet=list(self.sym_to_char.values()),
            show_progress=False,
        )
        self.tokenizer.train_from_iterator(pua_corpus, trainer=trainer, length=len(pua_corpus))

        assert self.tokenizer.token_to_id("<BOS>") == self.BOS_IDX
        assert self.tokenizer.token_to_id("<PAD>") == self.PAD_IDX
        assert self.tokenizer.token_to_id("<EOS>") == self.EOS_IDX
        assert self.tokenizer.token_to_id("<UNK>") == self.UNK_IDX

        if verbose:
            final_v = len(self)
            merges = max(0, final_v - len(self.SPECIAL_TOKENS) - base_n)
            stop_why = f"hit cap ({vocab_size:,})" if final_v >= vocab_size else f"min_freq={min_frequency}"
            print(
                f"[BPE-SELFIES FIT] mode={self.pretok_mode} | vocab={final_v:,} in {time.time()-t0:.1f}s "
                f"(4 specials + {base_n} base symbols + {merges:,} merges | stop={stop_why})"
            )
        return self

    def encode_selfies_to_ids(self, selfies_str):
        pua = self._selfies_to_pua(selfies_str, update_vocab=False)
        return list(self.tokenizer.encode(pua).ids)

    def encode_selfies_batch_to_ids(self, selfies_list):
        pua_list = [self._selfies_to_pua(s, update_vocab=False) for s in selfies_list]
        return [enc.ids for enc in self.tokenizer.encode_batch(pua_list)]

    def encode_smiles_to_ids(self, smi):
        try:
            s = sf.encoder(smi)
        except Exception:
            return None
        if not s:
            return None
        return self.encode_selfies_to_ids(s)

    def convert_ids_to_tokens(self, ids):
        out = []
        for tid in ids:
            raw = self.tokenizer.id_to_token(int(tid))
            if raw is None:
                out.append("<UNK>")
            elif raw in self.SPECIAL_TOKENS:
                out.append(raw)
            else:
                out.append("".join(self.char_to_sym.get(ch, "") for ch in raw))
        return out

    def build_id2tok(self):
        return self.convert_ids_to_tokens(range(len(self)))

    def decode(self, ids, to_smiles=True):
        clean_ids = []
        for tid in ids:
            tid = int(tid)
            if tid == self.BOS_IDX or tid == self.UNK_IDX:
                continue
            if tid == self.EOS_IDX or tid == self.PAD_IDX:
                break
            clean_ids.append(tid)
        selfies_str = "".join(self.convert_ids_to_tokens(clean_ids))
        return (sf.decoder(selfies_str) if selfies_str else "") if to_smiles else selfies_str

    def to_payload(self):
        return {
            "sym_to_char": self.sym_to_char,
            "hf_tokenizer": self.tokenizer.to_str(),
            "pretok_mode": self.pretok_mode,
        }

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_payload(), f)
        print(f"[BPE-SELFIES SAVE] Saved tokenizer to '{path}' (vocab={len(self):,}, mode={self.pretok_mode})")

    @classmethod
    def from_payload(cls, payload):
        obj = cls(pretok_mode=payload.get("pretok_mode", "raw"))
        obj.sym_to_char = payload["sym_to_char"]
        obj.char_to_sym = {ch: sym for sym, ch in obj.sym_to_char.items()}
        obj.tokenizer = Tokenizer.from_str(payload["hf_tokenizer"])
        assert obj.tokenizer.token_to_id("<BOS>") == obj.BOS_IDX
        assert obj.tokenizer.token_to_id("<PAD>") == obj.PAD_IDX
        assert obj.tokenizer.token_to_id("<EOS>") == obj.EOS_IDX
        assert obj.tokenizer.token_to_id("<UNK>") == obj.UNK_IDX
        return obj

    @classmethod
    def load(cls, path):
        assert os.path.exists(path), f"BPE-SELFIES vocab file not found: {path}"
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        obj = cls.from_payload(payload)
        print(
            f"[BPE-SELFIES LOAD] Loaded '{path}' "
            f"(vocab={len(obj):,}, base_symbols={len(obj.sym_to_char)}, mode={obj.pretok_mode})"
        )
        return obj


# ==============================================================================
# [2/9] EXACT STATE-AWARE [4, V] SELFIES TOKEN PHYSICS TABLE (OVERLOAD FSM)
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
    'Tc': 97.9072124,  'Ru': 101.9043441, 'Rh': 102.9054980, 'Pd': 105.9034804,
    'Ag': 106.9050916, 'Cd': 113.90336509,'In': 114.90387878,'Sn': 119.90220163,
    'Sb': 120.9038120, 'Te': 129.90622275,'I': 126.9044719,  'Xe': 131.90415509,
    'Cs': 132.90545196,'Ba': 137.90524700,'La': 138.9063563, 'Ce': 139.9054431,
    'Pr': 140.9076576, 'Nd': 141.9077290, 'Pm': 144.9127559, 'Sm': 151.9197397,
    'Eu': 152.9212380, 'Gd': 157.9241123, 'Tb': 158.9253547, 'Dy': 163.9291819,
    'Ho': 164.9303288, 'Er': 165.9302995, 'Tm': 168.9342179, 'Yb': 173.9388664,
    'Lu': 174.9407752, 'Hf': 179.9465570, 'Ta': 180.9479958, 'W': 183.9509309,
    'Re': 186.9557501, 'Os': 191.9614770, 'Ir': 192.9629216, 'Pt': 194.9647917,
    'Au': 196.96656879,'Hg': 201.9706434, 'Tl': 204.9744278, 'Pb': 207.9766525,
    'Bi': 208.9803991, 'Po': 208.9824308, 'At': 209.9871479, 'Rn': 222.0175782,
    'Fr': 223.0197360, 'Ra': 226.0254103, 'Ac': 227.0277523, 'Th': 232.0380558,
    'Pa': 231.0358842, 'U': 238.0507884,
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

TRACKED_ELEMS = {'C': 0, 'N': 1, 'O': 2, 'S': 3, 'P': 4, 'F': 5, 'Cl': 6, 'Br': 7, 'I': 8}
ODD_VAL_ELEMS = {'N', 'P', 'F', 'Cl', 'Br', 'I'}
SELFIES_MAX_H = {
    'C': 4, 'N': 3, 'O': 2, 'S': 2, 'P': 3, 'B': 3, 'Si': 4,
    'F': 1, 'Cl': 1, 'Br': 1, 'I': 1, 'Se': 2, 'As': 3,
}

# Matches SELFIES v2.x symbols inside a BPE-SELFIES token string (no external dependency needed in parser)
_SF_SYM_RE    = re.compile(r'\[[^\]]+\]|\.')
_SF_BRANCH_RE = re.compile(r'^\[(?:[=/#\\]{0,2})Branch([123])(?:_\d+)?\]$')
_SF_RING_RE   = re.compile(r'^\[(?:Expl)?(?:[=/#\\]{0,2})Ring([123])\]$')
_SF_ATOM_RE   = re.compile(
    r'^\[([=/#\\]{0,2})(\d*)([A-Z][a-z]?)(@{1,2})?(?:H(\d*))?([+-]\d+|[+-]+)?(?:H(\d*))?(?:expl)?\]$'
)


def parse_selfies_token_physics_stateful(tok_str, p_in=0):
    """
    Exact finite-state physics parser for a BPE-SELFIES token under incoming index-overload state
    `p_in in {0, 1, 2, 3}` (how many leading symbols are consumed as Branch/Ring numeric indices).

    Returns:
      (p_out, heavy_mass, elems_9, min_h, max_h, net_charge, odd_val, has_other, n_rings)
    """
    p = int(p_in)
    heavy_mass = 0.0
    elems = np.zeros(9, dtype=np.float32)
    min_h = max_h = net_charge = odd_val = has_other = n_rings = n_branches = 0

    for sym in _SF_SYM_RE.findall(tok_str):
        if p > 0:
            # Overloaded numeric index symbol for a preceding [Branch{1,2,3}] or [Ring{1,2,3}]
            p -= 1
            continue

        if sym == '.' or sym == '[nop]':
            continue

        m_br = _SF_BRANCH_RE.match(sym)
        if m_br:
            p = int(m_br.group(1))
            n_branches += 1
            continue

        m_rg = _SF_RING_RE.match(sym)
        if m_rg:
            p = int(m_rg.group(1))
            n_rings += 1
            continue

        m_at = _SF_ATOM_RE.match(sym)
        if not m_at:
            has_other = 1
            continue

        bond_s, iso_s, elem_s, _, h1_s, chg_s, h2_s = m_at.groups()

        chg = 0
        if chg_s:
            sign = 1 if chg_s[0] == '+' else -1
            rest_c = chg_s[1:]
            chg = sign * (int(rest_c) if rest_c.isdigit() else len(chg_s))
        net_charge += chg

        # Check explicit H count (e.g., [NH1], [C@@H1], [OH0], [NH3+1])
        has_expl_h = False
        expl_h_cnt = 0
        if h1_s is not None:
            has_expl_h = True
            expl_h_cnt = int(h1_s) if h1_s != '' else 1
        elif h2_s is not None:
            has_expl_h = True
            expl_h_cnt = int(h2_s) if h2_s != '' else 1
        elif 'H' in sym[1 + len(bond_s) + len(iso_s) + len(elem_s):-1]:
            has_expl_h = True
            expl_h_cnt = 1

        if elem_s == 'H':
            if iso_s == '2':
                heavy_mass += MONOISOTOPIC_MASS['D']
                has_other = 1
            elif iso_s == '3':
                heavy_mass += MONOISOTOPIC_MASS['T']
                has_other = 1
            else:
                min_h += 1 + expl_h_cnt
                max_h += 1 + expl_h_cnt
        else:
            if iso_s:
                heavy_mass += float(int(iso_s))
                has_other = 1
            elif elem_s in MONOISOTOPIC_MASS:
                heavy_mass += MONOISOTOPIC_MASS[elem_s]
            else:
                has_other = 1

            if elem_s in TRACKED_ELEMS:
                elems[TRACKED_ELEMS[elem_s]] += 1.0
            else:
                has_other = 1

            if elem_s in ODD_VAL_ELEMS:
                odd_val += 1

            if has_expl_h:
                min_h += expl_h_cnt
                max_h += expl_h_cnt
            else:
                # Bond-order-aware lossless upper bound on implicit H for Kekulized SELFIES atoms
                bond_used = 3 if '#' in bond_s else (2 if '=' in bond_s else 0)
                base_h = SELFIES_MAX_H.get(elem_s, 4)
                max_h += max(0, base_h - bond_used + abs(chg))

    return p, heavy_mass, elems, min_h, max_h, net_charge, odd_val, has_other, n_rings, n_branches


def compute_pending_states_batch(y_tokens, tok_next_pending):
    """
    Computes exact incoming `pending_idx` state [B, T] (values in 0..3) for every token step
    across a batch `y_tokens` [B, T] using `tok_next_pending` [4, V].
    """
    B, T = y_tokens.shape
    cur_p = torch.zeros((B,), dtype=torch.long, device=y_tokens.device)
    p_list = []
    for t in range(T):
        p_list.append(cur_p)
        cur_p = tok_next_pending[cur_p, y_tokens[:, t]]
    return torch.stack(p_list, dim=1), cur_p


def _unreverse_packed_batch(y_rev_tokens, bos_id, pad_id, eos_id):
    """
    Un-reverses a batch of `[BOS] + rev_ids + [EOS] + [PAD...]` tensors [B, L]
    back to forward order `[BOS] + fwd_ids + [EOS] + [PAD...]` for exact forward FSM auditing.
    """
    arr = y_rev_tokens.cpu().numpy()
    N, L = arr.shape
    out = np.full((N, L), pad_id, dtype=np.int64)
    for i in range(N):
        row = arr[i]
        # Content sits strictly between position 0 (BOS) and first EOS/PAD
        content = []
        for t in range(1, L):
            v = int(row[t])
            if v == eos_id or v == pad_id:
                break
            content.append(v)
        out[i, 0] = bos_id
        if content:
            out[i, 1 : 1 + len(content)] = content[::-1]
        out[i, 1 + len(content)] = eos_id
    return torch.from_numpy(out)


def build_reversed_selfies_token_physics_table(
    id2tok_list, y_train_rev_toks, train_mws, bos_id, pad_id, eos_id, unk_id=3,
    y_val_rev_toks=None, val_mws=None, run_device=None,
):
    """
    Builds exact Order-Invariant 1D [V] Commutative Physics Tables for Reversed BPE-SELFIES:
      1. Runs the exact forward [4, V] parser across p_in in {0..3} and scans TRAIN (un-reversed)
         to count exact empirical (p_in, tid) occurrences.
      2. Sets `tok_min_tot_mass[tid]` = min over empirically observed states p (100% lossless lower
         bound for reversed beam overshoot pruning — never falsely prunes standalone index symbols!).
      3. Computes occurrence-weighted expected heavy mass, 9-element counts, ring counts, and branch
         counts across states p in {0..3}.
      4. Fits 1D Ridge regression directly on commutative bag-of-tokens (`X @ w_tot ~= exact_mw`),
         clamped cleanly to `[tok_min_tot_mass, max_possible_tot]`.
      5. Computes `tok_starts_with_op[tid]` (True if token begins with `[Branch*]` or `[Ring*]`)
         so reversed constrained beam search never emits `<EOS>` right after a leading operator!
    """
    t0 = time.time()
    dev = run_device if run_device is not None else device
    V = len(id2tok_list)
    specials = {bos_id, pad_id, eos_id}
    if unk_id is not None:
        specials.add(unk_id)

    tok_next_p   = np.zeros((4, V), dtype=np.int64)
    tok_heavy4   = np.zeros((4, V), dtype=np.float32)
    tok_elems4   = np.zeros((4, V, 9), dtype=np.float32)
    tok_min_h4   = np.zeros((4, V), dtype=np.float32)
    tok_max_h4   = np.zeros((4, V), dtype=np.float32)
    tok_charge4  = np.zeros((4, V), dtype=np.int32)
    tok_odd_val4 = np.zeros((4, V), dtype=np.int32)
    tok_other4   = np.zeros((4, V), dtype=np.uint8)
    tok_rings4   = np.zeros((4, V), dtype=np.float32)
    tok_branch4  = np.zeros((4, V), dtype=np.float32)
    tok_start_op = np.zeros((V,), dtype=np.bool_)

    for tid in range(V):
        if tid in specials:
            tok_next_p[:, tid] = np.arange(4, dtype=np.int64)
            continue
        syms_t = _SF_SYM_RE.findall(id2tok_list[tid])
        if syms_t and (_SF_BRANCH_RE.match(syms_t[0]) or _SF_RING_RE.match(syms_t[0])):
            tok_start_op[tid] = True
        for p_in in range(4):
            po, hm, el, mnh, mxh, cg, ov, ho, nr, nb = parse_selfies_token_physics_stateful(
                id2tok_list[tid], p_in=p_in
            )
            tok_next_p[p_in, tid]   = po
            tok_heavy4[p_in, tid]   = hm
            tok_elems4[p_in, tid]   = el
            tok_min_h4[p_in, tid]   = mnh
            tok_max_h4[p_in, tid]   = mxh
            tok_charge4[p_in, tid]  = cg
            tok_odd_val4[p_in, tid] = ov
            tok_other4[p_in, tid]   = ho
            tok_rings4[p_in, tid]   = float(nr)
            tok_branch4[p_in, tid]  = float(nb)

    tok_min_tot4 = (tok_heavy4 + tok_min_h4 * H_MASS).astype(np.float32)
    tok_max_tot0 = (tok_heavy4[0] + tok_max_h4[0] * H_MASS).astype(np.float32)

    # Scan TRAIN (un-reversed to forward order) to measure exact (p_in, tid) empirical occupancy
    occ = np.zeros((4, V), dtype=np.float64)
    if len(y_train_rev_toks) > 0:
        next_p_t = torch.from_numpy(tok_next_p)
        chunk = 16384
        for st in range(0, len(y_train_rev_toks), chunk):
            en = min(st + chunk, len(y_train_rev_toks))
            yf = _unreverse_packed_batch(y_train_rev_toks[st:en], bos_id, pad_id, eos_id)
            p_seq, _ = compute_pending_states_batch(yf, next_p_t)
            p_flat = p_seq.numpy().ravel()
            t_flat = yf.numpy().ravel()
            np.add.at(occ, (p_flat, t_flat), 1.0)
        for sp_id in specials:
            if 0 <= sp_id < V:
                occ[:, sp_id] = 0.0

    # Collapse [4, V] -> exact 1D [V] commutative tables
    tok_min_tot = np.zeros((V,), dtype=np.float32)
    tok_heavy   = np.zeros((V,), dtype=np.float32)
    tok_elems   = np.zeros((V, 9), dtype=np.float32)
    tok_min_h   = np.zeros((V,), dtype=np.float32)
    tok_max_h   = np.zeros((V,), dtype=np.float32)
    tok_charge  = np.zeros((V,), dtype=np.int32)
    tok_odd_val = np.zeros((V,), dtype=np.int32)
    tok_other   = np.zeros((V,), dtype=np.uint8)
    tok_rings   = np.zeros((V,), dtype=np.float32)
    tok_branch  = np.zeros((V,), dtype=np.float32)

    n_multi_state = 0
    for tid in range(V):
        if tid in specials:
            continue
        cnt_t = occ[:, tid]
        tot_c = cnt_t.sum()
        if tot_c > 0:
            active_p = np.where(cnt_t > 0)[0]
            if len(active_p) > 1 or active_p[0] > 0:
                n_multi_state += 1
            w_p = (cnt_t / tot_c).astype(np.float32)
            tok_min_tot[tid] = float(tok_min_tot4[active_p, tid].min())
            tok_heavy[tid]   = float((w_p * tok_heavy4[:, tid]).sum())
            tok_elems[tid]   = (w_p[:, None] * tok_elems4[:, tid, :]).sum(axis=0)
            tok_min_h[tid]   = float(tok_min_h4[active_p, tid].min())
            tok_max_h[tid]   = float(tok_max_h4[active_p, tid].max())
            tok_rings[tid]   = float((w_p * tok_rings4[:, tid]).sum())
            tok_branch[tid]  = float((w_p * tok_branch4[:, tid]).sum())
        else:
            tok_min_tot[tid] = tok_min_tot4[0, tid]
            tok_heavy[tid]   = tok_heavy4[0, tid]
            tok_elems[tid]   = tok_elems4[0, tid]
            tok_min_h[tid]   = tok_min_h4[0, tid]
            tok_max_h[tid]   = tok_max_h4[0, tid]
            tok_rings[tid]   = tok_rings4[0, tid]
            tok_branch[tid]  = tok_branch4[0, tid]
        tok_charge[tid]  = int(tok_charge4[0, tid])
        tok_odd_val[tid] = int(tok_odd_val4[0, tid])
        tok_other[tid]   = int(tok_other4[0, tid])

    # Default expected total mass before commutative bag-of-tokens Ridge fit
    tok_exp_tot = np.clip(tok_heavy + 0.5 * (tok_min_h + tok_max_h) * H_MASS, tok_min_tot, tok_max_tot0).astype(np.float32)

    if len(y_train_rev_toks) > 0:
        N_m = len(y_train_rev_toks)
        min_tot_t = torch.from_numpy(tok_min_tot).to(dev)
        XtX = torch.zeros((V, V), dtype=torch.float32, device=dev)
        Xty = torch.zeros((V,), dtype=torch.float32, device=dev)
        chunk = 8192
        for st in range(0, N_m, chunk):
            en = min(st + chunk, N_m)
            yt = y_train_rev_toks[st:en].long().to(dev)
            mw = torch.from_numpy(train_mws[st:en].astype(np.float32)).to(dev)
            valid_mw = mw > 1.0
            if not valid_mw.any():
                continue
            yt = yt[valid_mw]
            mw = mw[valid_mw]
            min_sum = min_tot_t[yt].sum(dim=1)
            y_res   = (mw - min_sum).clamp(min=0.0, max=400.0)

            B_c = yt.size(0)
            X = torch.zeros((B_c, V), dtype=torch.float32, device=dev)
            X.scatter_add_(1, yt, torch.ones_like(yt, dtype=torch.float32))
            for sp_id in specials:
                if 0 <= sp_id < V:
                    X[:, sp_id] = 0.0
            XtX.addmm_(X.t(), X)
            Xty.addmv_(X.t(), y_res)

        reg = 25.0 * torch.eye(V, dtype=torch.float32, device=dev)
        w_res_fit = torch.linalg.solve(XtX + reg, Xty).cpu().numpy()
        max_res   = np.maximum(tok_max_tot0 - tok_min_tot, 0.0)
        w_res_fit = np.clip(w_res_fit, 0.0, max_res).astype(np.float32)
        tok_exp_tot = (tok_min_tot + w_res_fit).astype(np.float32)
        for sp_id in specials:
            if 0 <= sp_id < V:
                tok_exp_tot[sp_id] = 0.0
                tok_min_tot[sp_id] = 0.0

    if y_val_rev_toks is not None and val_mws is not None and len(y_val_rev_toks) > 0:
        n_aud = min(2000, len(y_val_rev_toks))
        yt_v  = y_val_rev_toks[:n_aud].long().numpy()
        mw_v  = val_mws[:n_aud]
        et_v  = tok_exp_tot[yt_v].sum(axis=1)
        mt_v  = tok_min_tot[yt_v].sum(axis=1)
        # Last token before EOS in reversed sequence == first token of forward SELFIES!
        lens_v = (yt_v != pad_id).sum(axis=1)
        last_tok_idx = np.clip(lens_v - 2, 1, yt_v.shape[1] - 1)
        last_tok_ids = yt_v[np.arange(n_aud), last_tok_idx]
        clean_start  = ~tok_start_op[last_tok_ids]
        valid_v = mw_v > 1.0
        exp_mae = float(np.mean(np.abs(mw_v[valid_v] - et_v[valid_v])))
        lb_ok   = float(np.mean(mt_v[valid_v] <= mw_v[valid_v] + 0.05) * 100.0)
        st_ok   = float(np.mean(clean_start[valid_v]) * 100.0)
        print(
            f"[REV-SELFIES 1D PHYSICS | V={V:,} in {time.time()-t0:.1f}s] "
            f"Ridge ExpTotMass MAE={exp_mae:.2f} Da | Lossless LB Pass={lb_ok:.2f}% | "
            f"VAL Clean Start Closure (~starts_with_op)={st_ok:.2f}% | MultiStateToks={n_multi_state}/{V}"
        )

    return {
        "tok_heavy_mass":     torch.from_numpy(tok_heavy),
        "tok_exp_tot_mass":   torch.from_numpy(tok_exp_tot),
        "tok_min_tot_mass":   torch.from_numpy(tok_min_tot),
        "tok_elem_counts":    torch.from_numpy(tok_elems),
        "tok_min_h":          torch.from_numpy(tok_min_h),
        "tok_max_h":          torch.from_numpy(tok_max_h),
        "tok_charge":         torch.from_numpy(tok_charge),
        "tok_odd_val":        torch.from_numpy(tok_odd_val),
        "tok_has_other":      torch.from_numpy(tok_other),
        "tok_rings":          torch.from_numpy(tok_rings),
        "tok_branches":       torch.from_numpy(tok_branch),
        "tok_starts_with_op": torch.from_numpy(tok_start_op),
    }


# ==============================================================================
# [3/9] 4,096-BIT MULTI-RADIUS/PHARM/PATH FP, ATOM COUNTS & DISCRETE STRUCT HEADS
# ==============================================================================
def _make_fp_generators(b_r2, b_r3, b_fc, b_path):
    if _HAS_FP_GEN:
        g_r2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=b_r2)
        g_r3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=b_r3)
        g_fc = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=b_fc,
            atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
        )
        g_pt = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=5, fpSize=b_path)
        return g_r2, g_r3, g_fc, g_pt
    return None, None, None, None


def _compute_mol_struct_vec(mol):
    """Returns (atom_counts_12_log1p, struct_cls_7_uint8) cleanly for any RDKit Mol."""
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
        min(n_rings,   7),
        min(n_arom,    5),
        min(counts[2], 7),
        min(counts[3], 11),
        min(counts[4], 3),
        min(n_hal,     5),
        min(counts[5], 1),
    ], dtype=np.uint8)
    return ac, s_cls


def _compute_mol_fp_chunk(args):
    smiles_chunk, b_r2, b_r3, b_fc, b_path, b_maccs = args
    fp_dim  = b_r2 + b_r3 + b_fc + b_path + b_maccs
    n_bytes = (fp_dim + 7) // 8
    N = len(smiles_chunk)

    packed_fps  = np.zeros((N, n_bytes), dtype=np.uint8)
    atom_counts = np.zeros((N, 12), dtype=np.float32)
    struct_cls  = np.zeros((N, len(STRUCT_CLS_SPECS)), dtype=np.uint8)
    exact_mws   = np.zeros((N,), dtype=np.float64)

    g_r2, g_r3, g_fc, g_pt = _make_fp_generators(b_r2, b_r3, b_fc, b_path)
    a_r2 = np.zeros((b_r2,),    dtype=np.uint8)
    a_r3 = np.zeros((b_r3,),    dtype=np.uint8)
    a_fc = np.zeros((b_fc,),    dtype=np.uint8)
    a_pt = np.zeros((b_path,),  dtype=np.uint8)
    a_mk = np.zeros((b_maccs,), dtype=np.uint8)
    full = np.zeros((fp_dim,),  dtype=np.uint8)

    o1 = b_r2
    o2 = o1 + b_r3
    o3 = o2 + b_fc
    o4 = o3 + b_path

    for i, smi in enumerate(smiles_chunk):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue

        exact_mws[i] = float(Descriptors.ExactMolWt(mol))
        if g_r2 is not None:
            DataStructs.ConvertToNumpyArray(g_r2.GetFingerprint(mol), a_r2)
            DataStructs.ConvertToNumpyArray(g_r3.GetFingerprint(mol), a_r3)
            DataStructs.ConvertToNumpyArray(g_fc.GetFingerprint(mol), a_fc)
            DataStructs.ConvertToNumpyArray(g_pt.GetFingerprint(mol), a_pt)
        else:
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=b_r2), a_r2)
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=b_r3), a_r3)
            DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=b_fc, useFeatures=True), a_fc)
            DataStructs.ConvertToNumpyArray(Chem.RDKFingerprint(mol, maxPath=5, fpSize=b_path), a_pt)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), a_mk)

        full[0:o1]  = a_r2
        full[o1:o2] = a_r3
        full[o2:o3] = a_fc
        full[o3:o4] = a_pt
        full[o4:]   = a_mk
        packed_fps[i] = np.packbits(full)

        ac, sc = _compute_mol_struct_vec(mol)
        atom_counts[i] = ac
        struct_cls[i]  = sc

    return packed_fps, atom_counts, struct_cls, exact_mws


def build_unique_mol_fingerprints(mols_df, split_name):
    t0 = time.time()
    N = len(mols_df)
    n_cls = len(STRUCT_CLS_SPECS)
    if N == 0:
        n_bytes = (CFG["FP_DIM"] + 7) // 8
        return (
            np.zeros((0, n_bytes), dtype=np.uint8),
            np.zeros((0, 12), dtype=np.float32),
            np.zeros((0, n_cls), dtype=np.uint8),
            np.zeros((0,), dtype=np.float64),
        )

    smi_list = mols_df["normalized_smiles"].tolist()
    n_workers = min(4, max(1, (os.cpu_count() or 2)))
    chunk_size = max(1000, math.ceil(N / (n_workers * 4)))
    chunks = [
        (
            smi_list[i : i + chunk_size],
            CFG["MORGAN_R2_BITS"], CFG["MORGAN_R3_BITS"],
            CFG["FCFP_R2_BITS"], CFG["RDKIT_PATH_BITS"], CFG["MACCS_BITS"],
        )
        for i in range(0, N, chunk_size)
    ]

    if n_workers > 1 and N >= 4000:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(_compute_mol_fp_chunk, chunks))
    else:
        results = [_compute_mol_fp_chunk(c) for c in chunks]

    packed_fps  = np.concatenate([r[0] for r in results], axis=0)
    atom_counts = np.concatenate([r[1] for r in results], axis=0)
    struct_cls  = np.concatenate([r[2] for r in results], axis=0)
    exact_mws   = np.concatenate([r[3] for r in results], axis=0)
    mem_mb = packed_fps.nbytes / (1024 ** 2)
    avg_bits = np.unpackbits(packed_fps[:min(2000, N)], axis=1)[:, :CFG["FP_DIM"]].sum(axis=1).mean()
    print(
        f"[FP-4096 | {split_name:<8}] {N:>7,} unique mols in {time.time()-t0:5.1f}s | "
        f"Packed={packed_fps.shape} ({mem_mb:.1f} MB) | AvgOnBits={avg_bits:.1f}/{CFG['FP_DIM']}"
    )
    return packed_fps, atom_counts, struct_cls, exact_mws


# ==============================================================================
# [4/9] RAM-LEAN 76-PEAK PREPROCESSING + ON-GPU 7-CHANNEL CROSS-POLARITY EXPANSION
# ==============================================================================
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
    charge_match = re.search(r'\](\d*)([+-])$', s)
    if charge_match:
        z = int(charge_match.group(1)) if charge_match.group(1) else 1
        polarity = 1 if charge_match.group(2) == '+' else -1
    else:
        z, polarity = 1, 0
    inner = s[s.find('[') + 1 : s.rfind(']')]
    m_match = re.match(r'^(\d*)M(.*)$', inner)
    if not m_match:
        return 0.0, z, 1
    n = int(m_match.group(1)) if m_match.group(1) else 1
    rest = m_match.group(2).strip()
    mass_shift = 0.0
    if rest:
        for term in re.findall(r'[+-][^+-]+', rest):
            sign = 1.0 if term[0] == '+' else -1.0
            body = term[1:].strip()
            mult_match = re.match(r'^(\d+)(.+)$', body)
            mult, formula = (int(mult_match.group(1)), mult_match.group(2)) if mult_match else (1, body)
            mass_shift += sign * mult * _formula_mass(formula)
    mass_shift -= polarity * z * ELECTRON_MASS
    return mass_shift, z, n


def parse_clean_collision_energy(df):
    N = len(df)
    ev_scale = float(CFG["CE_EV_SCALE"])
    out = np.zeros((N, 4), dtype=np.float32)
    if "collision_energy_ev" not in df.columns:
        return out, 0.0, 0.0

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

    return out, float(out[:, 2].mean() * 100.0), float(out[:, 3].mean() * 100.0)


def expand_spec4_to_spec7(spec4, ce, ion, prec):
    """
    Expands RAM-lean 4-channel peaks [mz_da, intensity, neutral_loss_da, active_mask]
    into full 7-channel cross-polarity peaks:
      [mz_da, intensity, neutral_loss_da, peak_ce_norm, peak_pol_sign, peak_adduct_shift, active_mask]
    """
    active = spec4[..., 3:4]
    pk_ce  = ce[..., 0:1].unsqueeze(-2).expand_as(active) * active
    pk_pol = (ion[..., 0:1] - ion[..., 1:2]).unsqueeze(-2).expand_as(active) * active
    pk_shf = prec[..., 1:2].unsqueeze(-2).expand_as(active) * active
    return torch.cat([spec4[..., :3], pk_ce, pk_pol, pk_shf, active], dim=-1)


def build_v55_spectral_tensors(df, split_name="SPLIT"):
    t0 = time.time()
    N = len(df)
    max_peaks = CFG["MAX_PEAKS"]
    min_int   = CFG["MIN_INTENSITY"]
    max_mz    = CFG["MAX_PRECURSOR_MZ"]

    spectra = np.zeros((N, max_peaks, 4), dtype=np.float32)
    raw_mz = np.nan_to_num(df["precursor_mz"].to_numpy(dtype=np.float64), nan=0.0)

    if "adduct" in df.columns:
        adducts = df["adduct"]
        parsed  = {a: parse_adduct_params(a) for a in adducts.dropna().unique()}
        shifts  = adducts.map({k: v[0] for k, v in parsed.items()}).fillna(0.0).to_numpy(dtype=np.float64)
        z       = adducts.map({k: v[1] for k, v in parsed.items()}).fillna(1.0).to_numpy(dtype=np.float64)
        n       = adducts.map({k: v[2] for k, v in parsed.items()}).fillna(1.0).to_numpy(dtype=np.float64)
        corr_mz = np.clip((raw_mz * z - shifts) / n, 0.0, None)
        add_str_s = adducts.astype(str)
        is_prot = add_str_s.isin(["[M+H]+", "[M-H]-"]).to_numpy(dtype=np.float32)
        is_sod  = add_str_s.str.contains("Na", regex=False).to_numpy(dtype=np.float32)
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

    ion_series = df["ionization_mode"].astype(str).str.lower() if "ionization_mode" in df.columns else pd.Series(["positive"] * N)
    is_pos = ion_series.str.contains(r"pos|\+").to_numpy(dtype=np.float32)
    is_neg = ion_series.str.contains(r"neg|-").to_numpy(dtype=np.float32)
    ionization = np.stack([is_pos, is_neg], axis=1).astype(np.float32)

    ce, ev_pct, step_pct = parse_clean_collision_energy(df)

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

    active_avg = spectra[:, :, 3].sum(axis=1).mean() if N > 0 else 0.0
    ram_gb = spectra.nbytes / (1024 ** 3)
    print(
        f"[PREPROC | {split_name:<8}] N={N:>9,} | AvgPeaks={active_avg:4.1f}/{max_peaks} ({ram_gb:.2f} GB) | "
        f"CE(known={ev_pct:4.1f}%, stepped={step_pct:4.1f}%) | PrecMean={corr_mz.mean() if N else 0:.1f} Da | {time.time()-t0:.1f}s"
    )

    return {
        "spectra":    torch.from_numpy(spectra),
        "precursor":  torch.from_numpy(precursor),
        "raw_mz":     torch.from_numpy(raw_mz.astype(np.float32)),
        "ionization": torch.from_numpy(ionization),
        "ce":         torch.from_numpy(ce),
        "mol_idx":    df["mol_idx"].to_numpy(dtype=np.int32),
        "neutral_da": corr_mz.astype(np.float64),
    }


# ==============================================================================
# [5/9] MULTIPROCESSED SMILES->SELFIES CONVERSION & RANDOMIZED SELFIES VARIANTS
# ==============================================================================
def _smiles_to_selfies_chunk(smi_chunk):
    out = []
    for smi in smi_chunk:
        try:
            s = sf.encoder(smi)
            out.append(s if s else None)
        except Exception:
            out.append(None)
    return out


def convert_smiles_list_to_selfies_parallel(smiles_list, split_name="SPLIT"):
    t0 = time.time()
    N = len(smiles_list)
    if N == 0:
        return []
    n_workers = min(4, max(1, (os.cpu_count() or 2)))
    chunk_size = max(1000, math.ceil(N / (n_workers * 4)))
    chunks = [smiles_list[i : i + chunk_size] for i in range(0, N, chunk_size)]

    if n_workers > 1 and N >= 4000:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            parts = list(ex.map(_smiles_to_selfies_chunk, chunks))
    else:
        parts = [_smiles_to_selfies_chunk(c) for c in chunks]

    flat = [s for part in parts for s in part]
    failed = sum(1 for s in flat if s is None)
    print(
        f"[SMILES->SELFIES | {split_name:<8}] {N - failed:,}/{N:,} valid in {time.time()-t0:5.1f}s "
        f"({N/max(time.time()-t0, 1e-6):,.0f} mol/s | failed={failed:,})"
    )
    return flat


def _rand_selfies_strings_worker(args):
    smi_chunk, num_rand, seed_offset = args
    rng_local = random.Random(MODEL_SEED + seed_offset)
    out_rows = []
    for smi in smi_chunk:
        mol = Chem.MolFromSmiles(smi) if num_rand > 0 else None
        row = []
        for _ in range(num_rand):
            s_rand = None
            if mol is not None:
                try:
                    # RDKit random atom order -> valid randomized SELFIES traversal!
                    r_smi = Chem.MolToSmiles(mol, doRandom=True, canonical=False, isomericSmiles=False)
                    s_rand = sf.encoder(r_smi)
                except Exception:
                    s_rand = None
            row.append(s_rand)
        out_rows.append(row)
    return out_rows


def precompute_randomized_selfies_variants(smiles_list, canon_tokens, tokenizer, num_rand=2, max_len=64):
    """
    Precomputes `num_rand` randomized-traversal BPE-SELFIES views per unique TRAIN molecule.
    Workers run ONLY RDKit + `sf.encoder` (zero Rust tokenizer inside forked processes!),
    then the main process runs fast multi-threaded Rust `encode_batch`.
    """
    t0 = time.time()
    N = len(smiles_list)
    bos_id, pad_id, eos_id, unk_id = (
        tokenizer.BOS_IDX, tokenizer.PAD_IDX, tokenizer.EOS_IDX, tokenizer.UNK_IDX
    )
    canon_np = canon_tokens.numpy().astype(np.int16)

    if num_rand <= 0 or CFG["RAND_SELFIES_PROB"] <= 0.0:
        arr = canon_np[:, None, :]
        lens = (arr != pad_id).sum(axis=-1).astype(np.int16)
        return torch.from_numpy(arr), lens

    n_workers = min(4, max(1, (os.cpu_count() or 2)))
    chunk_size = max(1000, math.ceil(N / (n_workers * 4)))
    chunks = [
        (smiles_list[i : i + chunk_size], num_rand, i)
        for i in range(0, N, chunk_size)
    ]

    if n_workers > 1 and N >= 4000:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            parts = list(ex.map(_rand_selfies_strings_worker, chunks))
    else:
        parts = [_rand_selfies_strings_worker(c) for c in chunks]

    all_rows = [row for part in parts for row in part]

    # Batch-encode all valid randomized SELFIES strings in Rust in one sweep
    flat_selfies = []
    flat_coords  = []
    for i, row in enumerate(all_rows):
        for k, s_rand in enumerate(row, start=1):
            if s_rand:
                flat_selfies.append(s_rand)
                flat_coords.append((i, k))

    variants_np = np.full((N, 1 + num_rand, max_len), pad_id, dtype=np.int16)
    variants_np[:, 0, :] = canon_np
    for k in range(1, 1 + num_rand):
        variants_np[:, k, :] = canon_np

    max_content = max_len - 2
    accepted = 0
    if flat_selfies:
        batch_ids = tokenizer.encode_selfies_batch_to_ids(flat_selfies)
        for (i, k), ids in zip(flat_coords, batch_ids):
            if 1 <= len(ids) <= max_content and (unk_id not in ids):
                rev_ids = ids[::-1] if CFG["REVERSE_TOKENS"] else ids
                variants_np[i, k, :] = pad_id
                variants_np[i, k, 0] = bos_id
                variants_np[i, k, 1 : 1 + len(rev_ids)] = np.asarray(rev_ids, dtype=np.int16)
                variants_np[i, k, 1 + len(rev_ids)] = eos_id
                accepted += 1

    lens_np = (variants_np != pad_id).sum(axis=-1).astype(np.int16)
    mem_mb  = variants_np.nbytes / (1024 ** 2)
    print(
        f"[PRE-RAND-RSF] Built {1+num_rand} REVERSED SELFIES variants for {N:,} unique train mols in {time.time()-t0:.1f}s "
        f"| Accepted={accepted:,}/{N*num_rand:,} | Shape={variants_np.shape} ({mem_mb:.1f} MB) | "
        f"CanonAvgLen={lens_np[:,0].mean():.1f} | RandAvgLen={lens_np[:,1:].mean():.1f}"
    )
    return torch.from_numpy(variants_np), lens_np


# ==============================================================================
# [6/9] CROSS-POLARITY VECTORIZED LOADER & 3-MODE EVALUATION DATASETS
# ==============================================================================
class DomainBalancedCrossPolLoader:
    """
    Vectorized length-bucketed loader supporting true 1-, 2-, and 3-spectrum Cross-Polarity + Multi-CE packing!
    """
    def __init__(
        self, spec_dict, y_variants, y_lens, fp_packed, atom_counts, struct_cls, is_e180_only,
        batch_size=384, sampling_mode="domain_balanced",
        exp_sqrt_max=4, e180_max=1, rand_selfies_prob=0.35,
        pack2_prob=0.22, pack3_prob=0.18, drop_last=True,
    ):
        self.spectra     = spec_dict["spectra"]
        self.precursor   = spec_dict["precursor"]
        self.raw_mz      = spec_dict["raw_mz"]
        self.ionization  = spec_dict["ionization"]
        self.ce          = spec_dict["ce"]

        self.y_variants  = y_variants
        self.y_lens      = y_lens
        self.fp_packed_t = torch.from_numpy(fp_packed)
        self.atom_t      = torch.from_numpy(atom_counts)
        self.struct_t    = torch.from_numpy(struct_cls)

        self.batch_size        = int(batch_size)
        self.rand_selfies_prob = float(rand_selfies_prob)
        self.pack2_prob        = float(pack2_prob)
        self.pack3_prob        = float(pack3_prob)
        self.num_rand          = int(y_variants.shape[1] - 1)
        self.drop_last         = bool(drop_last)

        mol_idx_arr = spec_dict["mol_idx"]
        order = np.argsort(mol_idx_arr, kind="stable")
        sorted_mols = mol_idx_arr[order]
        self.flat_rows = order.astype(np.int32)

        num_mols = y_variants.shape[0]
        counts = np.bincount(sorted_mols, minlength=num_mols).astype(np.int32)
        offsets = np.zeros(num_mols + 1, dtype=np.int32)
        np.cumsum(counts, out=offsets[1:])
        self.mol_counts  = counts
        self.mol_offsets = offsets

        visit_mols = []
        e180_visits = exp_visits = 0
        for m_idx in range(num_mols):
            n_spec = int(counts[m_idx])
            if n_spec == 0:
                continue
            if sampling_mode == "domain_balanced":
                if is_e180_only[m_idx]:
                    repeats = min(e180_max, max(1, int(round(math.sqrt(n_spec)))))
                    e180_visits += repeats
                else:
                    repeats = min(exp_sqrt_max, max(1, int(round(math.sqrt(n_spec)))))
                    exp_visits += repeats
            elif sampling_mode == "sqrt":
                repeats = min(exp_sqrt_max, max(1, int(round(math.sqrt(n_spec)))))
                exp_visits += repeats
            else:
                repeats = 1
                exp_visits += 1
            visit_mols.extend([m_idx] * repeats)

        self.visit_mols   = np.array(visit_mols, dtype=np.int32)
        self.visit_starts = offsets[self.visit_mols]
        self.visit_counts = counts[self.visit_mols]
        self.n_visits     = len(self.visit_mols)
        tot_v = max(1, e180_visits + exp_visits)
        print(
            f"[VECTOR-LOADER v5.6-REV-SF] ({sampling_mode}, bs={batch_size}, XPolPack={pack2_prob+pack3_prob:.0%}): "
            f"{self.n_visits:,} visits/epoch ({len(self):,} batches) | "
            f"ExpShare={exp_visits/tot_v*100:.1f}% vs E180-Only={e180_visits/tot_v*100:.1f}%"
        )

    def __len__(self):
        return self.n_visits // self.batch_size if self.drop_last else math.ceil(self.n_visits / self.batch_size)

    def __iter__(self):
        c = self.visit_counts
        off_a = (np.random.random(self.n_visits) * c).astype(np.int32)
        row_a = self.flat_rows[self.visit_starts + off_a]

        has2 = c >= 2
        off_b = np.where(has2, (off_a + 1 + (np.random.random(self.n_visits) * np.maximum(1, c - 1)).astype(np.int32)) % np.maximum(1, c), off_a)
        row_b = self.flat_rows[self.visit_starts + off_b]

        has3 = c >= 3
        off_c = np.where(has3, (off_b + 1 + (np.random.random(self.n_visits) * np.maximum(1, c - 2)).astype(np.int32)) % np.maximum(1, c), off_b)
        off_c = np.where(has3 & (off_c == off_a), (off_c + 1) % np.maximum(1, c), off_c)
        row_c = self.flat_rows[self.visit_starts + off_c]

        u_pack = np.random.random(self.n_visits)
        pack_k = np.ones(self.n_visits, dtype=np.int8)
        pack_k = np.where(has2 & (u_pack < (self.pack2_prob + self.pack3_prob)), 2, pack_k)
        pack_k = np.where(has3 & (u_pack < self.pack3_prob), 3, pack_k)

        if self.num_rand > 0 and self.rand_selfies_prob > 0.0:
            use_rand = np.random.random(self.n_visits) < self.rand_selfies_prob
            var_ids  = np.where(use_rand, np.random.randint(1, self.num_rand + 1, size=self.n_visits), 0)
        else:
            var_ids  = np.zeros(self.n_visits, dtype=np.int32)

        visit_lens = self.y_lens[self.visit_mols, var_ids].astype(np.float32)
        noisy_lens = visit_lens + np.random.uniform(0.0, 3.0, size=self.n_visits).astype(np.float32)
        sorted_pos = np.argsort(noisy_lens, kind="quicksort")

        for b_i in np.random.permutation(len(self)):
            st = int(b_i) * self.batch_size
            en = min(st + self.batch_size, self.n_visits)
            pos = sorted_pos[st:en]

            b_ra   = torch.from_numpy(row_a[pos]).long()
            b_rb   = torch.from_numpy(row_b[pos]).long()
            b_rc   = torch.from_numpy(row_c[pos]).long()
            b_pk   = torch.from_numpy(pack_k[pos])
            b_mols = torch.from_numpy(self.visit_mols[pos]).long()
            b_vars = torch.from_numpy(var_ids[pos]).long()
            max_b_len = max(2, int(visit_lens[pos].max()))

            yield (
                self.spectra[b_ra], self.spectra[b_rb], self.spectra[b_rc], b_pk,
                self.precursor[b_ra], self.precursor[b_rb], self.precursor[b_rc],
                self.raw_mz[b_ra],
                self.ionization[b_ra], self.ionization[b_rb], self.ionization[b_rc],
                self.ce[b_ra], self.ce[b_rb], self.ce[b_rc],
                self.y_variants[b_mols, b_vars, :max_b_len].long(),
                self.fp_packed_t[b_mols],
                self.atom_t[b_mols],
                self.struct_t[b_mols].long(),
                max_b_len,
            )


class MoleculeEvalDataset(Dataset):
    """
    Supports 3 evaluation modes matching v5.5 SMILES apples-to-apples:
      - pack_mode="single"         : 1 spectrum per molecule
      - pack_mode="same_adduct"    : <=3 same-polarity, same-adduct spectra spread across CE
      - pack_mode="cross_polarity" : <=3 diverse spectra prioritizing opposite polarity / different adduct + CE spread
    """
    def __init__(self, spec_dict, y_mol_tokens, fp_packed, atom_counts, struct_cls, pack_mode="single", max_pack=3):
        self.spectra      = spec_dict["spectra"]
        self.precursor    = spec_dict["precursor"]
        self.raw_mz       = spec_dict["raw_mz"]
        self.ionization   = spec_dict["ionization"]
        self.ce           = spec_dict["ce"]
        self.neutral_da   = spec_dict["neutral_da"]
        self.y_mol_tokens = y_mol_tokens
        self.fp_packed    = fp_packed
        self.atom_counts  = atom_counts
        self.struct_cls   = struct_cls
        self.fp_dim       = CFG["FP_DIM"]
        self.pack_mode    = str(pack_mode)
        self.max_pack     = int(max_pack)
        self.max_peaks    = self.spectra.size(1)

        groups = defaultdict(list)
        for row_idx, m_idx in enumerate(spec_dict["mol_idx"]):
            groups[int(m_idx)].append(row_idx)
        self.mol_ids  = sorted(groups.keys())
        self.mol_rows = [groups[m] for m in self.mol_ids]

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
                cand = [
                    r for r in rows
                    if torch.equal(self.ionization[r], ion) and abs(float(self.raw_mz[r] - rmz)) < 0.05
                ]
                cand_sorted = sorted(cand, key=lambda r: float(self.ce[r, 0]))
                if len(cand_sorted) > self.max_pack:
                    idxs = np.linspace(0, len(cand_sorted) - 1, self.max_pack).round().astype(int)
                    chosen = [cand_sorted[j] for j in idxs]
                else:
                    chosen = cand_sorted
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

        fp = torch.from_numpy(np.unpackbits(self.fp_packed[m])[:self.fp_dim].astype(np.float32))
        ac = torch.from_numpy(self.atom_counts[m])
        sc = torch.from_numpy(self.struct_cls[m].astype(np.int64))
        return (
            spec, prec, rmz, ion, ce,
            self.y_mol_tokens[m].long(), fp, ac, sc,
            torch.tensor(self.neutral_da[r0], dtype=torch.float64),
            m,
        )


# ==============================================================================
# [7/9] v5.5 ARCHITECTURE: 5L CROSS-POLARITY 2D ENC + 4096-FP + SELFIES MCT DEC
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


class CrossPolarityPairwiseMassBias2D(nn.Module):
    """
    Turbo Shared Cross-Polarity 2D Pairwise Mass-Difference Bias:
      Computes ONE shared [B, H, 77, 77] bias (5x less VRAM & ~8x less bandwidth than [B, 5, H, 77, 77]!)
      with native-dtype softcap and a learned per-layer, per-head multiplier `layer_scale [L_enc, H, 1, 1]`.
    """
    def __init__(self, enc_layers, n_heads, num_freqs=14, hidden_dim=24, max_period=1000.0, min_period=0.005):
        super().__init__()
        self.enc_layers = enc_layers
        self.n_heads    = n_heads
        periods = torch.exp(torch.linspace(math.log(max_period), math.log(min_period), num_freqs))
        self.register_buffer("inv_periods", 1.0 / periods)
        self.shared_mlp = nn.Sequential(nn.Linear(3 + 2 * num_freqs, hidden_dim), nn.SiLU())
        self.head_proj  = nn.Linear(hidden_dim, n_heads)
        self.layer_scale = nn.Parameter(torch.ones(enc_layers, n_heads, 1, 1))
        nn.init.normal_(self.head_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head_proj.bias)

    def forward(self, node_mzs, node_pol, node_shift, node_valid, out_dtype):
        B, N = node_mzs.shape
        dm = (node_mzs.unsqueeze(2) - node_mzs.unsqueeze(1)).float()
        angles = torch.remainder(dm.unsqueeze(-1) * self.inv_periods, 1.0) * (2.0 * math.pi)
        lin_dm = (dm * 0.001).unsqueeze(-1)

        same_pol_b = (node_pol.unsqueeze(2) * node_pol.unsqueeze(1)) > 0.5
        same_add_b = ((node_shift.unsqueeze(2) - node_shift.unsqueeze(1)).abs() < 0.002) & same_pol_b

        feat = torch.cat([
            lin_dm.to(out_dtype),
            torch.sin(angles).to(out_dtype),
            torch.cos(angles).to(out_dtype),
            same_pol_b.unsqueeze(-1).to(out_dtype),
            same_add_b.unsqueeze(-1).to(out_dtype),
        ], dim=-1)
        bias = self.head_proj(self.shared_mlp(feat))
        bias = 10.0 * torch.tanh(bias * 0.1)
        pair_valid = node_valid.unsqueeze(2) & node_valid.unsqueeze(1)
        bias = bias * pair_valid.unsqueeze(-1).to(bias.dtype)
        return bias.permute(0, 3, 1, 2).contiguous()  # [B, H, 77, 77]


class ResidualPeakSpotlight(nn.Module):
    """
    Turbo Shared Residual-Peak Spotlight:
      Outputs [B, H, Q, 80] (4x less VRAM & bandwidth) modulated by per-layer `layer_scale [L_dec, H, 1, 1]`.
    """
    def __init__(self, dec_layers, n_heads, num_freqs=8, hidden_dim=24, max_period=500.0, min_period=0.5):
        super().__init__()
        self.dec_layers = dec_layers
        self.n_heads    = n_heads
        periods = torch.exp(torch.linspace(math.log(max_period), math.log(min_period), num_freqs))
        self.register_buffer("inv_periods", 1.0 / periods)
        in_dim = 2 * (1 + 2 * num_freqs)
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.SiLU())
        self.head_proj = nn.Linear(hidden_dim, n_heads)
        self.layer_scale = nn.Parameter(torch.ones(dec_layers, n_heads, 1, 1))
        nn.init.normal_(self.head_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head_proj.bias)

    def forward(self, rem_mass, built_mass, peak_mzs, peak_valid, out_dtype):
        B, Q = rem_mass.shape
        dm_rem = (rem_mass.float().unsqueeze(-1) - peak_mzs.float().unsqueeze(1))
        dm_blt = (built_mass.float().unsqueeze(-1) - peak_mzs.float().unsqueeze(1))

        cyc_r = torch.remainder(dm_rem.unsqueeze(-1) * self.inv_periods, 1.0) * (2.0 * math.pi)
        cyc_b = torch.remainder(dm_blt.unsqueeze(-1) * self.inv_periods, 1.0) * (2.0 * math.pi)

        feat = torch.cat([
            (dm_rem * 0.002).unsqueeze(-1).to(out_dtype), torch.sin(cyc_r).to(out_dtype), torch.cos(cyc_r).to(out_dtype),
            (dm_blt * 0.002).unsqueeze(-1).to(out_dtype), torch.sin(cyc_b).to(out_dtype), torch.cos(cyc_b).to(out_dtype),
        ], dim=-1)

        bias = self.head_proj(self.mlp(feat))
        bias = 10.0 * torch.tanh(bias * 0.1)
        bias = bias * peak_valid[:, None, :, None].to(bias.dtype)
        bias = bias.permute(0, 3, 1, 2)  # [B, H, Q, P]
        return F.pad(bias, (1, 3), value=0.0).contiguous()


class PreLNEncoderLayer2D(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim, dropout=0.10):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads  = n_heads
        self.head_dim = d_model // n_heads
        self.norm1  = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.proj   = nn.Linear(d_model, d_model)
        self.drop   = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, attn_bias_4d, valid_mask):
        B, M, D = x.shape
        h = self.norm1(x)
        # Contiguous [B, M, H, Dh] QK-Norm -> zero-copy transpose into SDPA!
        q = self.q_norm(self.q_proj(h).view(B, M, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(B, M, self.n_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_bias_4d.to(q.dtype),
            dropout_p=self.drop.p if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(B, M, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x * valid_mask.unsqueeze(-1).to(x.dtype)


class PreLNDecoderLayerMCT(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim, dropout=0.10):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads  = n_heads
        self.head_dim = d_model // n_heads

        self.norm1     = nn.LayerNorm(d_model)
        self.sa_q      = nn.Linear(d_model, d_model)
        self.sa_k      = nn.Linear(d_model, d_model)
        self.sa_v      = nn.Linear(d_model, d_model)
        self.sa_q_norm = nn.LayerNorm(self.head_dim)
        self.sa_k_norm = nn.LayerNorm(self.head_dim)
        self.sa_out    = nn.Linear(d_model, d_model)

        self.norm2     = nn.LayerNorm(d_model)
        self.ca_q      = nn.Linear(d_model, d_model)
        self.ca_k      = nn.Linear(d_model, d_model)
        self.ca_v      = nn.Linear(d_model, d_model)
        self.ca_q_norm = nn.LayerNorm(self.head_dim)
        self.ca_k_norm = nn.LayerNorm(self.head_dim)
        self.ca_out    = nn.Linear(d_model, d_model)

        self.norm3 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def precompute_cross_kv(self, mem):
        B, M, D = mem.shape
        k_c = self.ca_k_norm(self.ca_k(mem).view(B, M, self.n_heads, self.head_dim)).transpose(1, 2)
        v_c = self.ca_v(mem).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        return k_c, v_c

    def forward(self, x, mem, cross_bias_4d):
        B, T, D = x.shape
        h = self.norm1(x)
        q = self.sa_q_norm(self.sa_q(h).view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.sa_k_norm(self.sa_k(h).view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        v = self.sa_v(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        sa = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.drop.p if self.training else 0.0
        )
        x = x + self.drop(self.sa_out(sa.transpose(1, 2).reshape(B, T, D)))

        h2 = self.norm2(x)
        q_c = self.ca_q_norm(self.ca_q(h2).view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        k_c, v_c = self.precompute_cross_kv(mem)
        ca = F.scaled_dot_product_attention(
            q_c, k_c, v_c, attn_mask=cross_bias_4d.to(q_c.dtype),
            dropout_p=self.drop.p if self.training else 0.0,
        )
        x = x + self.drop(self.ca_out(ca.transpose(1, 2).reshape(B, T, D)))
        x = x + self.ffn(self.norm3(x))
        return x

    def forward_step_beam(self, x_step, past_k, past_v, mem_k, mem_v, cross_bias_4d):
        B, K, D = x_step.shape
        H, Dh = self.n_heads, self.head_dim

        h = self.norm1(x_step)
        q = self.sa_q_norm(self.sa_q(h).view(B, K, H, Dh)).unsqueeze(3)
        k = self.sa_k_norm(self.sa_k(h).view(B, K, H, Dh)).unsqueeze(3)
        v = self.sa_v(h).view(B, K, H, Dh).unsqueeze(3)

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
        q_c = self.ca_q_norm(self.ca_q(h2).view(B, K, H, Dh)).transpose(1, 2)
        ca = F.scaled_dot_product_attention(q_c, mem_k, mem_v, attn_mask=cross_bias_4d.to(q_c.dtype))
        x = x + self.ca_out(ca.transpose(1, 2).reshape(B, K, D))
        x = x + self.ffn(self.norm3(x))
        return x, k, v


class SpectralMCTTransformerV56SelfiesReversed(nn.Module):
    """
    v5.6-Turbo BPE-SELFIES REVERSED Backbone (80 Tensor-Core-aligned memory tokens):
      5-Layer Cross-Polarity Shared-2D-Bias Encoder (Contiguous QK-Norm) + 4,096-bit FP + 46-Class Struct
      + 4-Layer MCT Decoder using fast 1D [V] Commutative Reversed Physics (zero FSM loop!)
      + Clean Lossless Overshoot-Only + Leading-Operator EOS Guarded Constrained Beam Search.
    """
    ENCODER_MODULE_PREFIXES = (
        "mz_enc.", "nl_enc.", "prec_m_enc.", "int_ce_pol_enc.", "peak_fuse.",
        "meta_extra_enc.", "meta_fuse.", "reg_tokens", "mod_type_emb.",
        "pair_bias_2d.", "enc_layers.", "enc_norm.", "pool_attn.",
        "fp_head.", "atom_head.", "struct_cls_head.",
        "fp_prefix_proj.", "atom_struct_prefix_proj.",
    )

    def __init__(
        self,
        vocab_size,
        tok_physics_dict,
        fp_dim=4096,
        atom_dim=12,
        struct_cls_dim=STRUCT_CLS_TOTAL,
        d_model=512,
        n_heads=8,
        enc_layers=5,
        dec_layers=4,
        ffn_dim=1536,
        enc_dropout=0.10,
        dec_dropout=0.15,
        mass_freqs=32,
        pair_freqs=14,
        pair_hidden=24,
        countdown_freqs=24,
        spot_freqs=8,
        spot_hidden=24,
        prefix_noise_std=0.04,
        prefix_drop_prob=0.10,
        countdown_noise_da=0.003,
        bos_idx=0, pad_idx=1, eos_idx=2, unk_idx=3, max_len=64,
    ):
        super().__init__()
        self.vocab_size         = vocab_size
        self.d_model            = d_model
        self.enc_layers_n       = enc_layers
        self.dec_layers         = dec_layers
        self.bos_idx            = bos_idx
        self.pad_idx            = pad_idx
        self.eos_idx            = eos_idx
        self.unk_idx            = unk_idx
        self.max_len            = max_len
        self.prefix_noise_std   = float(prefix_noise_std)
        self.prefix_drop_prob   = float(prefix_drop_prob)
        self.countdown_noise_da = float(countdown_noise_da)

        # Exact 1D [V] order-invariant commutative BPE-SELFIES token physics tables stored as checkpoint buffers
        for k_buf, t_buf in tok_physics_dict.items():
            self.register_buffer(k_buf, t_buf.clone())
        self.register_buffer("_elem9_idx", torch.tensor([0, 2, 3, 4, 5, 6, 7, 8, 9], dtype=torch.long))

        # --- 5-Layer Cross-Polarity 2D-Pairwise Encoder ---
        mass_d = d_model // 2
        self.mz_enc     = SinusoidalMassEncoder(mass_d, num_freqs=mass_freqs, max_period=2000.0, min_period=0.005)
        self.nl_enc     = SinusoidalMassEncoder(mass_d, num_freqs=mass_freqs, max_period=2000.0, min_period=0.005)
        self.prec_m_enc = SinusoidalMassEncoder(d_model, num_freqs=mass_freqs, max_period=2000.0, min_period=0.005)

        self.int_ce_pol_enc = nn.Sequential(nn.Linear(7, mass_d), nn.LayerNorm(mass_d), nn.SiLU())
        self.peak_fuse      = nn.Sequential(nn.Linear(mass_d * 3, d_model), nn.LayerNorm(d_model), nn.SiLU())

        self.meta_extra_enc = nn.Sequential(nn.Linear(13, d_model // 2), nn.LayerNorm(d_model // 2), nn.SiLU())
        self.meta_fuse      = nn.Sequential(nn.Linear(d_model + d_model // 2, d_model), nn.LayerNorm(d_model), nn.SiLU())

        self.reg_tokens   = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)
        self.mod_type_emb = nn.Embedding(3, d_model)

        self.pair_bias_2d = CrossPolarityPairwiseMassBias2D(
            enc_layers=enc_layers, n_heads=n_heads, num_freqs=pair_freqs, hidden_dim=pair_hidden,
        )
        self.enc_layers = nn.ModuleList([
            PreLNEncoderLayer2D(d_model, n_heads, ffn_dim, enc_dropout) for _ in range(enc_layers)
        ])
        self.enc_norm = nn.LayerNorm(d_model)

        # --- 4,096-Bit FP Head + 12-Atom/Ring Head + 46-Class Discrete Structural Count Head ---
        self.pool_attn = nn.Linear(d_model, 1)
        self.fp_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(enc_dropout),
            nn.Linear(d_model * 2, fp_dim),
        )
        self.atom_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, atom_dim),
        )
        self.struct_cls_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(enc_dropout),
            nn.Linear(d_model, struct_cls_dim),
        )

        # Closed-loop calibrated prefix projections (slots 78 & 79)
        self.fp_prefix_proj = nn.Sequential(
            nn.Linear(fp_dim, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(dec_dropout),
            nn.Linear(d_model, d_model), nn.LayerNorm(d_model),
        )
        self.atom_struct_prefix_proj = nn.Sequential(
            nn.Linear(atom_dim + struct_cls_dim, d_model // 2), nn.LayerNorm(d_model // 2), nn.SiLU(),
            nn.Linear(d_model // 2, d_model), nn.LayerNorm(d_model),
        )

        # --- Running Mass/Atom/Ring-Countdown & Dynamic Residual-Peak Spotlight ---
        cd_d = d_model // 4
        self.cd_rem_exp_enc   = SinusoidalMassEncoder(cd_d, num_freqs=countdown_freqs, max_period=2000.0, min_period=0.01)
        self.cd_rem_heavy_enc = SinusoidalMassEncoder(cd_d, num_freqs=countdown_freqs, max_period=2000.0, min_period=0.01)
        self.cd_state_enc     = nn.Sequential(nn.Linear(13, cd_d), nn.LayerNorm(cd_d), nn.SiLU())
        self.cd_fuse          = nn.Sequential(nn.Linear(cd_d * 3, d_model), nn.LayerNorm(d_model))
        self.cd_gate          = nn.Parameter(torch.tensor(0.20273255))  # 1.25 * tanh(0.2027) = 0.250

        self.peak_spotlight = ResidualPeakSpotlight(
            dec_layers=dec_layers, n_heads=n_heads, num_freqs=spot_freqs, hidden_dim=spot_hidden,
        )

        # --- 4-Layer MCT Decoder ---
        self.token_emb  = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_emb    = nn.Embedding(max_len + 2, d_model)
        self.emb_drop   = nn.Dropout(dec_dropout)
        self.dec_blocks = nn.ModuleList([
            PreLNDecoderLayerMCT(d_model, n_heads, ffn_dim, dec_dropout) for _ in range(dec_layers)
        ])
        self.dec_norm         = nn.LayerNorm(d_model)
        self.fc_out           = nn.Linear(d_model, vocab_size)
        self.first_token_head = nn.Linear(d_model * 2, vocab_size)

    @staticmethod
    def struct_logits_to_probs(struct_logits):
        probs = []
        off = 0
        for _, n_cls in STRUCT_CLS_SPECS:
            probs.append(torch.softmax(struct_logits[:, off : off + n_cls].float(), dim=-1))
            off += n_cls
        return torch.cat(probs, dim=-1)

    def _pred_elems_and_rings(self, atom_preds):
        raw_log1p = atom_preds.detach().float().clamp(min=0.0, max=6.0)
        pred_elems_9 = torch.expm1(raw_log1p[:, self._elem9_idx])
        pred_rings   = torch.expm1(raw_log1p[:, 10])
        return pred_elems_9, pred_rings

    def _compute_fuel_embedding(
        self, rem_exp_mass, rem_heavy_mass, cum_elems, pred_elems_9,
        neutral_M_q, cum_branches, cum_rings, pred_rings, out_dtype,
    ):
        """
        13-dim live commutative physical state for REVERSED BPE-SELFIES:
          - 9 dims: remaining predicted heavy-element counts (C, N, O, S, P, F, Cl, Br, I)
          - 1 dim : Nitrogen-rule parity of remaining nominal mass
          - 1 dim : cumulative emitted branch operators (cum_branches / 10.0)
          - 1 dim : remaining predicted rings (pred_rings - cum_rings) / 5.0
          - 1 dim : mass build progress (1 - rem_exp_mass / neutral_M)
        """
        rem_elems   = ((pred_elems_9.unsqueeze(1) - cum_elems) / 10.0).clamp(-5.0, 5.0)
        rem_n_par   = ((torch.round(neutral_M_q).long() - cum_elems[:, :, 1].long()) & 1).float().unsqueeze(-1)
        branch_norm = (cum_branches / 10.0).clamp(0.0, 5.0).unsqueeze(-1)
        rem_rings   = ((pred_rings.unsqueeze(1) - cum_rings) / 5.0).clamp(-3.0, 3.0).unsqueeze(-1)
        prog        = (1.0 - rem_exp_mass / neutral_M_q.clamp(min=10.0)).clamp(-0.5, 1.5).unsqueeze(-1)

        state_vec = torch.cat([rem_elems, rem_n_par, branch_norm, rem_rings, prog], dim=-1).to(out_dtype)
        e_rem = self.cd_rem_exp_enc(rem_exp_mass.to(out_dtype))
        e_hvy = self.cd_rem_heavy_enc(rem_heavy_mass.to(out_dtype))
        e_st  = self.cd_state_enc(state_vec)
        eff_gate = (1.25 * torch.tanh(self.cd_gate.float())).to(out_dtype)
        return eff_gate * self.cd_fuse(torch.cat([e_rem, e_hvy, e_st], dim=-1))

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
            self.mz_enc(mz_da), self.nl_enc(nl_da), self.int_ce_pol_enc(int_feats)
        ], dim=-1))
        peak_toks = peak_toks + self.mod_type_emb(torch.ones((1, P), dtype=torch.long, device=dev))

        p_m_emb     = self.prec_m_enc(precursor[:, 0])
        meta_extras = self.meta_extra_enc(torch.cat([precursor[:, 1:], ionization, ce], dim=-1))
        meta_tok    = self.meta_fuse(torch.cat([p_m_emb, meta_extras], dim=-1)).unsqueeze(1)
        meta_tok    = meta_tok + self.mod_type_emb(torch.zeros((1, 1), dtype=torch.long, device=dev))

        reg_toks = self.reg_tokens.expand(B, -1, -1).to(meta_tok.dtype)
        reg_toks = reg_toks + self.mod_type_emb(torch.full((1, 3), 2, dtype=torch.long, device=dev))

        mem = torch.cat([meta_tok, peak_toks, reg_toks], dim=1)  # [B, 80, D]
        meta_valid = torch.ones((B, 1), dtype=torch.bool, device=dev)
        reg_valid  = torch.ones((B, 3), dtype=torch.bool, device=dev)
        mem_valid  = torch.cat([meta_valid, s_valid, reg_valid], dim=1)

        node_mzs   = torch.cat([raw_mz.unsqueeze(1), mz_da], dim=1)
        meta_pol   = (ionization[:, 0:1] - ionization[:, 1:2])
        node_pol   = torch.cat([meta_pol, pk_pol], dim=1)
        node_shift = torch.cat([precursor[:, 1:2], pk_shf], dim=1)
        node_valid = torch.cat([(raw_mz > 0.5).unsqueeze(1), s_valid], dim=1)

        pw_77 = self.pair_bias_2d(node_mzs, node_pol, node_shift, node_valid, out_dtype=mem.dtype)
        pw_80 = F.pad(pw_77, (0, 3, 0, 3), value=0.0)  # [B, H, 80, 80]

        dec_mem_bias = torch.zeros((B, 1, 1, mem.size(1)), dtype=mem.dtype, device=dev)
        dec_mem_bias = dec_mem_bias.masked_fill(~mem_valid[:, None, None, :], -1e4)

        l_scales = self.pair_bias_2d.layer_scale.to(mem.dtype)
        for l_idx, layer in enumerate(self.enc_layers):
            mem = layer(mem, pw_80 * l_scales[l_idx] + dec_mem_bias, mem_valid)
        mem = self.enc_norm(mem) * mem_valid.unsqueeze(-1).to(mem.dtype)

        # Softmax pooling in FP32 for numerical cleanliness; keep heavy Linear heads in FP16 Tensor Cores!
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
        if self.training:
            if self.prefix_noise_std > 0.0:
                fp_in     = (fp_in + torch.randn_like(fp_in) * self.prefix_noise_std).clamp(0.0, 1.0)
                atom_in   = (atom_in + torch.randn_like(atom_in) * self.prefix_noise_std).clamp(min=0.0)
                struct_in = (struct_in + torch.randn_like(struct_in) * self.prefix_noise_std).clamp(0.0, 1.0)
            if self.prefix_drop_prob > 0.0:
                keep_p    = (torch.rand((B, 1), device=dev) >= self.prefix_drop_prob).float()
                fp_in     = fp_in * keep_p
                atom_in   = atom_in * keep_p
                struct_in = struct_in * keep_p

        fp_tok = self.fp_prefix_proj(fp_in.to(mem.dtype)).unsqueeze(1)
        as_tok = self.atom_struct_prefix_proj(torch.cat([atom_in, struct_in], dim=-1).to(mem.dtype)).unsqueeze(1)

        split_idx = 1 + P + 1  # 78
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
        pred_elems_9, pred_rings = self._pred_elems_and_rings(enc_pack["atom_preds"])

        B, T = y_in.shape
        if self.training and self.countdown_noise_da > 0.0:
            neutral_M = (neutral_M + torch.randn_like(neutral_M) * self.countdown_noise_da).clamp(min=1.0)
        neutral_M_q = neutral_M.unsqueeze(1).expand(B, T)

        # 100% vectorized 1D commutative reversed physics (zero sequential FSM loop!)
        cum_exp      = self.tok_exp_tot_mass[y_in].cumsum(dim=1)
        cum_heavy    = self.tok_heavy_mass[y_in].cumsum(dim=1)
        rem_exp      = neutral_M_q - cum_exp
        rem_heavy    = neutral_M_q - cum_heavy
        cum_elems    = self.tok_elem_counts[y_in].cumsum(dim=1)
        cum_rings    = self.tok_rings[y_in].cumsum(dim=1)
        cum_branches = self.tok_branches[y_in].cumsum(dim=1)

        pos = torch.arange(T, device=y_in.device).unsqueeze(0)
        base_emb = self.token_emb(y_in) + self.pos_emb(pos)
        fuel_emb = self._compute_fuel_embedding(
            rem_exp, rem_heavy, cum_elems, pred_elems_9,
            neutral_M_q, cum_branches, cum_rings, pred_rings, out_dtype=base_emb.dtype,
        )
        x = self.emb_drop(base_emb + fuel_emb)
        spot_base = self.peak_spotlight(rem_exp, cum_exp, peak_mzs, peak_valid, out_dtype=dec_mem.dtype)
        s_scales  = self.peak_spotlight.layer_scale.to(dec_mem.dtype)

        for l_idx, blk in enumerate(self.dec_blocks):
            x = blk(x, dec_mem, dec_mem_bias + spot_base * s_scales[l_idx])

        logits = self.fc_out(self.dec_norm(x))
        logits[:, 0, :] = logits[:, 0, :] + self.first_token_head(summary)
        return logits

    def forward(self, spectra7, precursor, raw_mz, ionization, ce, y_in):
        enc_pack = self.encode_spectra(spectra7, precursor, raw_mz, ionization, ce)
        logits   = self.decode_from_memory(enc_pack, y_in)
        return logits, enc_pack["fp_logits"], enc_pack["atom_preds"], enc_pack["struct_logits"]

    def sequence_logprob_from_memory(self, enc_pack, y_full, len_alpha=0.60):
        """
        BUG-FREE sequence log-likelihood [B] + UNMASKED raw_logits [B, T, V]:
          Clones logits BEFORE applying -1e9 special-token masks so downstream
          CrossEntropyLoss(label_smoothing=0.03) NEVER sees -1e9 entries!
        """
        y_in  = y_full[:, :-1]
        y_tgt = y_full[:, 1:]
        raw_logits = self.decode_from_memory(enc_pack, y_in)
        masked_logits = raw_logits.float().clone()
        masked_logits[:, :, self.bos_idx] = -1e9
        masked_logits[:, :, self.pad_idx] = -1e9
        if self.unk_idx is not None:
            masked_logits[:, :, self.unk_idx] = -1e9
        masked_logits[:, 0, self.eos_idx] = -1e9
        log_p  = F.log_softmax(masked_logits, dim=-1)
        valid  = (y_tgt != self.pad_idx)
        lens   = valid.sum(dim=1).float().clamp(min=1.0)
        tok_lp = torch.gather(log_p, 2, y_tgt.unsqueeze(-1)).squeeze(-1)
        seq_lp = (tok_lp * valid.float()).sum(dim=1) / (lens ** len_alpha)
        return seq_lp, raw_logits

    @torch.no_grad()
    def predict_beam(
        self, spectra7, precursor, raw_mz, ionization, ce,
        beam_width=200, max_gen_len=44, len_alpha=0.60,
        constrained=True,
        overshoot_tol_da=0.05, overshoot_ppm=50.0,
        eos_tol_da=0.018, eos_tol_ppm=18.0, eos_soft_penalty=0.0,
    ):
        B = spectra7.size(0)
        K = int(beam_width)
        V = self.vocab_size
        dev = spectra7.device
        max_gen_len = min(int(max_gen_len), self.max_len)

        enc_pack     = self.encode_spectra(spectra7, precursor, raw_mz, ionization, ce)
        dec_mem      = enc_pack["dec_mem"]
        dec_mem_bias = enc_pack["dec_mem_bias"]
        summary      = enc_pack["summary"]
        neutral_M    = enc_pack["neutral_M"]
        peak_mzs     = enc_pack["peak_mzs"]
        peak_valid   = enc_pack["peak_valid"]
        pred_elems_9, pred_rings = self._pred_elems_and_rings(enc_pack["atom_preds"])
        fp_probs     = torch.sigmoid(enc_pack["fp_logits"].float())
        struct_probs = self.struct_logits_to_probs(enc_pack["struct_logits"])
        cross_kvs    = [blk.precompute_cross_kv(dec_mem) for blk in self.dec_blocks]

        has_mw  = neutral_M > 1.0
        ov_tol  = torch.clamp(neutral_M * (overshoot_ppm * 1e-6), min=overshoot_tol_da)
        eos_tol = torch.clamp(neutral_M * (eos_tol_ppm * 1e-6),   min=eos_tol_da)

        bos  = torch.full((B, 1), self.bos_idx, dtype=torch.long, device=dev)
        z1_f = torch.zeros((B, 1), dtype=torch.float32, device=dev)
        z1_e = torch.zeros((B, 1, 9), dtype=torch.float32, device=dev)
        nm_1 = neutral_M.unsqueeze(1)

        base_0 = self.token_emb(bos) + self.pos_emb(torch.zeros((1, 1), dtype=torch.long, device=dev))
        fuel_0 = self._compute_fuel_embedding(
            nm_1, nm_1, z1_e, pred_elems_9, nm_1, z1_f, z1_f, pred_rings, out_dtype=base_0.dtype
        )
        x = base_0 + fuel_0
        spot_0 = self.peak_spotlight(nm_1, z1_f, peak_mzs, peak_valid, out_dtype=dec_mem.dtype)

        s_scales = self.peak_spotlight.layer_scale.to(dec_mem.dtype)
        past_ks, past_vs = [], []
        for l_idx, blk in enumerate(self.dec_blocks):
            x, pk, pv = blk.forward_step_beam(
                x, None, None, cross_kvs[l_idx][0], cross_kvs[l_idx][1], dec_mem_bias + spot_0 * s_scales[l_idx]
            )
            past_ks.append(pk.expand(B, K, -1, -1, -1).contiguous())
            past_vs.append(pv.expand(B, K, -1, -1, -1).contiguous())

        logits_1 = (self.fc_out(self.dec_norm(x))[:, 0, :] + self.first_token_head(summary)).float()
        logits_1[:, self.bos_idx] = -1e9
        logits_1[:, self.pad_idx] = -1e9
        logits_1[:, self.eos_idx] = -1e9
        if self.unk_idx is not None:
            logits_1[:, self.unk_idx] = -1e9

        if constrained:
            bad_1 = has_mw.unsqueeze(1) & (self.tok_min_tot_mass.unsqueeze(0) > (neutral_M + ov_tol).unsqueeze(1))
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

        # Step-1 1D commutative physics
        cur_exp_mass   = self.tok_exp_tot_mass[cur_tok]
        cur_heavy_mass = self.tok_heavy_mass[cur_tok]
        cur_min_tot    = self.tok_min_tot_mass[cur_tok]
        cur_elems      = self.tok_elem_counts[cur_tok]
        cur_min_h      = self.tok_min_h[cur_tok]
        cur_max_h      = self.tok_max_h[cur_tok]
        cur_charge     = self.tok_charge[cur_tok]
        cur_odd_val    = self.tok_odd_val[cur_tok]
        cur_has_other  = self.tok_has_other[cur_tok]
        cur_rings      = self.tok_rings[cur_tok]
        cur_branches   = self.tok_branches[cur_tok]

        nm_K = neutral_M.unsqueeze(1).expand(B, K)

        for step in range(2, max_gen_len):
            if finished.all():
                break

            rem_exp   = nm_K - cur_exp_mass
            rem_heavy = nm_K - cur_heavy_mass

            pos_id = torch.full((1, 1), step - 1, dtype=torch.long, device=dev)
            base_x = self.token_emb(cur_tok) + self.pos_emb(pos_id)
            fuel_x = self._compute_fuel_embedding(
                rem_exp, rem_heavy, cur_elems, pred_elems_9,
                nm_K, cur_branches, cur_rings, pred_rings, out_dtype=base_x.dtype,
            )
            x = base_x + fuel_x
            spot_s = self.peak_spotlight(rem_exp, cur_exp_mass, peak_mzs, peak_valid, out_dtype=dec_mem.dtype)

            new_ks, new_vs = [], []
            for l_idx, blk in enumerate(self.dec_blocks):
                x, pk, pv = blk.forward_step_beam(
                    x, past_ks[l_idx], past_vs[l_idx],
                    cross_kvs[l_idx][0], cross_kvs[l_idx][1],
                    dec_mem_bias + spot_s * s_scales[l_idx],
                )
                new_ks.append(pk)
                new_vs.append(pv)

            logits = self.fc_out(self.dec_norm(x)).float()
            logits[:, :, self.bos_idx] = -1e9
            logits[:, :, self.pad_idx] = -1e9
            if self.unk_idx is not None:
                logits[:, :, self.unk_idx] = -1e9

            if constrained:
                # 100% lossless 1D lower-bound mass overshoot mask
                max_allowed = (neutral_M + ov_tol).view(B, 1, 1)
                bad_mask = has_mw.view(B, 1, 1) & ((cur_min_tot.unsqueeze(-1) + self.tok_min_tot_mass.view(1, 1, V)) > max_allowed)

                # In reversed order, stopping now puts `cur_tok` at position 0 of the forward SELFIES:
                # block <EOS> if `cur_tok` begins with [Branch*] or [Ring*] (forward SELFIES always starts with an atom!)
                bad_mask[:, :, self.eos_idx] = bad_mask[:, :, self.eos_idx] | self.tok_starts_with_op[cur_tok]

                masked_logits = logits.masked_fill(bad_mask, -1e9)
                has_any = (masked_logits > -1e8).any(dim=-1, keepdim=True)
                logits = torch.where(has_any | finished.unsqueeze(-1), masked_logits, logits)

            log_p = F.log_softmax(logits, dim=-1)

            if constrained and eos_soft_penalty > 0.0:
                rem_h_mass = nm_K - cur_heavy_mass
                n_h_est    = torch.round(rem_h_mass / H_MASS)
                etol_K     = eos_tol.unsqueeze(1)
                h_mass_ok  = (
                    (rem_h_mass >= cur_min_h * H_MASS - etol_K)
                    & (n_h_est >= cur_min_h)
                    & (n_h_est <= cur_max_h)
                    & ((rem_h_mass - n_h_est * H_MASS).abs() <= etol_K)
                )
                parity_ok = (cur_has_other > 0) | (((cur_odd_val + n_h_est.long() + cur_charge) & 1) == 0)
                eos_exact = (~has_mw.unsqueeze(1)) | (h_mass_ok & parity_ok)
                eos_pen   = torch.where(
                    (~finished) & (~eos_exact),
                    torch.full_like(beam_scores, -float(eos_soft_penalty)),
                    torch.zeros_like(beam_scores),
                )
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

            cur_exp_mass   = torch.gather(cur_exp_mass,   1, parent_idx) + self.tok_exp_tot_mass[next_tok]
            cur_heavy_mass = torch.gather(cur_heavy_mass, 1, parent_idx) + self.tok_heavy_mass[next_tok]
            cur_min_tot    = torch.gather(cur_min_tot,    1, parent_idx) + self.tok_min_tot_mass[next_tok]
            cur_elems      = torch.gather(cur_elems,      1, parent_idx.unsqueeze(-1).expand(B, K, 9)) + self.tok_elem_counts[next_tok]
            cur_min_h      = torch.gather(cur_min_h,      1, parent_idx) + self.tok_min_h[next_tok]
            cur_max_h      = torch.gather(cur_max_h,      1, parent_idx) + self.tok_max_h[next_tok]
            cur_charge     = torch.gather(cur_charge,     1, parent_idx) + self.tok_charge[next_tok]
            cur_odd_val    = torch.gather(cur_odd_val,    1, parent_idx) + self.tok_odd_val[next_tok]
            cur_has_other  = torch.gather(cur_has_other,  1, parent_idx) | self.tok_has_other[next_tok]
            cur_rings      = torch.gather(cur_rings,      1, parent_idx) + self.tok_rings[next_tok]
            cur_branches   = torch.gather(cur_branches,   1, parent_idx) + self.tok_branches[next_tok]

            for l_idx in range(self.dec_layers):
                pk = new_ks[l_idx]
                pv = new_vs[l_idx]
                g_idx = parent_idx.view(B, K, 1, 1, 1).expand(-1, -1, pk.size(2), pk.size(3), pk.size(4))
                past_ks[l_idx] = torch.gather(pk, 1, g_idx)
                past_vs[l_idx] = torch.gather(pv, 1, g_idx)

        return seqs, beam_scores / (lengths ** len_alpha), fp_probs, struct_probs


class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.decay = float(decay)
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self._ema_params = list(self.ema.parameters())

    @torch.no_grad()
    def copy_from(self, model):
        self.ema.load_state_dict(model.state_dict())

    @torch.no_grad()
    def update(self, model):
        src_params = [p.detach() for p in model.parameters()]
        torch._foreach_lerp_(self._ema_params, src_params, 1.0 - self.decay)
        for b_ema, b_src in zip(self.ema.buffers(), model.buffers()):
            b_ema.copy_(b_src)


def compute_struct_cls_loss(struct_logits, struct_targets):
    tot = 0.0
    off = 0
    for h_idx, (_, n_cls) in enumerate(STRUCT_CLS_SPECS):
        tot = tot + F.cross_entropy(struct_logits[:, off : off + n_cls], struct_targets[:, h_idx])
        off += n_cls
    return tot / float(len(STRUCT_CLS_SPECS))


def apply_gpu_cross_polarity_pack_and_jitter(
    spec4_a, spec4_b, spec4_c, pack_k,
    prec_a, prec_b, prec_c,
    ion_a, ion_b, ion_c,
    ce_a, ce_b, ce_c,
    aug_scale=1.0,
):
    s7_a = expand_spec4_to_spec7(spec4_a, ce_a, ion_a, prec_a)
    spec = s7_a.clone()
    ion  = ion_a.clone()
    ce   = ce_a.clone()
    B, P, _ = spec.shape

    mask3 = (pack_k == 3)
    mask2 = (pack_k == 2)

    if mask2.any():
        s7_b2 = expand_spec4_to_spec7(spec4_b[mask2], ce_b[mask2], ion_b[mask2], prec_b[mask2])
        comb2 = torch.cat([s7_a[mask2], s7_b2], dim=1)
        key2  = torch.where(comb2[:, :, 6] > 0.5, comb2[:, :, 1], torch.full_like(comb2[:, :, 1], -1.0))
        _, top2 = torch.topk(key2, k=P, dim=1)
        spec[mask2] = torch.gather(comb2, 1, top2.unsqueeze(-1).expand(-1, -1, 7))
        ion[mask2]  = torch.maximum(ion_a[mask2], ion_b[mask2])

        ca, cb = ce_a[mask2], ce_b[mask2]
        ka, kb = ca[:, 2], cb[:, 2]
        denom  = (ka + kb).clamp(min=1.0)
        mean_ev = (ca[:, 0] * ka + cb[:, 0] * kb) / denom
        both_k  = (ka > 0.5) & (kb > 0.5)
        spread  = torch.where(both_k, (ca[:, 0] - cb[:, 0]).abs(), torch.maximum(ca[:, 1], cb[:, 1]))
        ce_new  = torch.zeros_like(ca)
        ce_new[:, 0] = mean_ev
        ce_new[:, 1] = spread
        ce_new[:, 2] = ((ka + kb) > 0.5).to(ca.dtype)
        ce_new[:, 3] = 1.0
        ce[mask2] = ce_new

    if mask3.any():
        s7_b3 = expand_spec4_to_spec7(spec4_b[mask3], ce_b[mask3], ion_b[mask3], prec_b[mask3])
        s7_c3 = expand_spec4_to_spec7(spec4_c[mask3], ce_c[mask3], ion_c[mask3], prec_c[mask3])
        comb3 = torch.cat([s7_a[mask3], s7_b3, s7_c3], dim=1)
        key3  = torch.where(comb3[:, :, 6] > 0.5, comb3[:, :, 1], torch.full_like(comb3[:, :, 1], -1.0))
        _, top3 = torch.topk(key3, k=P, dim=1)
        spec[mask3] = torch.gather(comb3, 1, top3.unsqueeze(-1).expand(-1, -1, 7))
        ion[mask3]  = torch.maximum(torch.maximum(ion_a[mask3], ion_b[mask3]), ion_c[mask3])

        ca, cb, cc = ce_a[mask3], ce_b[mask3], ce_c[mask3]
        ka, kb, kc = ca[:, 2], cb[:, 2], cc[:, 2]
        k_sum   = ka + kb + kc
        mean_ev = (ca[:, 0] * ka + cb[:, 0] * kb + cc[:, 0] * kc) / k_sum.clamp(min=1.0)
        evs_3   = torch.stack([ca[:, 0], cb[:, 0], cc[:, 0]], dim=1)
        kn_3    = torch.stack([ka > 0.5, kb > 0.5, kc > 0.5], dim=1)
        ev_max  = evs_3.masked_fill(~kn_3, -1.0).max(dim=1).values
        ev_min  = evs_3.masked_fill(~kn_3,  2.0).min(dim=1).values
        spread  = torch.where(k_sum >= 1.5, (ev_max - ev_min).clamp(min=0.0), torch.zeros_like(mean_ev))
        ce_new  = torch.zeros_like(ca)
        ce_new[:, 0] = mean_ev
        ce_new[:, 1] = spread
        ce_new[:, 2] = (k_sum > 0.5).to(ca.dtype)
        ce_new[:, 3] = 1.0
        ce[mask3] = ce_new

    active = spec[:, :, 6] > 0.5
    mz_std = CFG["AUG_MZ_STD_DA"] * aug_scale
    if mz_std > 0.0:
        mz_noise = torch.randn((B, P), device=spec.device, dtype=spec.dtype) * mz_std
        spec[:, :, 0] = torch.where(active, (spec[:, :, 0] + mz_noise).clamp(min=0.5), spec[:, :, 0])
        spec[:, :, 2] = torch.where(active, spec[:, :, 2] - mz_noise, spec[:, :, 2])

    int_j = CFG["AUG_INT_JITTER"] * aug_scale
    if int_j > 0.0:
        scale = 1.0 + (torch.rand((B, P), device=spec.device, dtype=spec.dtype) * 2.0 - 1.0) * int_j
        new_int = (spec[:, :, 1] * scale).clamp(min=0.0, max=1.0)
        max_int = new_int.max(dim=1, keepdim=True).values.clamp(min=1e-4)
        spec[:, :, 1] = torch.where(active, (new_int / max_int).clamp(0.0, 1.0), spec[:, :, 1])

    drop_p = CFG["AUG_WEAK_PEAK_DROP"] * aug_scale
    if drop_p > 0.0:
        weak = active & (spec[:, :, 1] < 0.25)
        drop = weak & (torch.rand((B, P), device=spec.device) < drop_p)
        spec = spec.masked_fill(drop.unsqueeze(-1), 0.0)

    return spec, ion, ce


# ==============================================================================
# [8/9] EVALUATION ENGINE (SELFIES DECODER CACHE + 4096-FP BERNLL + STRUCT LL)
# ==============================================================================
_EV_G_R2, _EV_G_R3, _EV_G_FC, _EV_G_PT = _make_fp_generators(
    CFG["MORGAN_R2_BITS"], CFG["MORGAN_R3_BITS"], CFG["FCFP_R2_BITS"], CFG["RDKIT_PATH_BITS"]
)
_STRUCT_OFFSETS = []
_off_tmp = 0
for _, _nc in STRUCT_CLS_SPECS:
    _STRUCT_OFFSETS.append(_off_tmp)
    _off_tmp += _nc
_STRUCT_OFFSETS_NP = np.array(_STRUCT_OFFSETS, dtype=np.int64)

_SF_DEC_CACHE = {}
_BASIC_CACHE  = {}
_FP_ST_CACHE  = {}


def decode_selfies_str_cached(selfies_str):
    if selfies_str in _SF_DEC_CACHE:
        return _SF_DEC_CACHE[selfies_str]
    try:
        smi = sf.decoder(selfies_str) if selfies_str else ""
    except Exception:
        smi = ""
    if len(_SF_DEC_CACHE) < 400_000:
        _SF_DEC_CACHE[selfies_str] = smi
    return smi


def parse_basic_cached(smi):
    if smi in _BASIC_CACHE:
        return _BASIC_CACHE[smi]
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        if len(_BASIC_CACHE) < 400_000:
            _BASIC_CACHE[smi] = None
        return None
    ik14 = MolToInchiKey(mol)[:14]
    can  = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    mw   = float(Descriptors.ExactMolWt(mol))
    res  = (ik14, can, mw)
    if len(_BASIC_CACHE) < 400_000:
        _BASIC_CACHE[smi] = res
    return res


def get_fp4096_and_struct_cached(can_smi):
    if can_smi in _FP_ST_CACHE:
        return _FP_ST_CACHE[can_smi]
    mol = Chem.MolFromSmiles(can_smi)
    if mol is None:
        return None

    b_r2, b_r3, b_fc, b_pt, b_mk = (
        CFG["MORGAN_R2_BITS"], CFG["MORGAN_R3_BITS"], CFG["FCFP_R2_BITS"], CFG["RDKIT_PATH_BITS"], CFG["MACCS_BITS"]
    )
    a_r2 = np.zeros((b_r2,), dtype=np.float32)
    a_r3 = np.zeros((b_r3,), dtype=np.float32)
    a_fc = np.zeros((b_fc,), dtype=np.float32)
    a_pt = np.zeros((b_pt,), dtype=np.float32)
    a_mk = np.zeros((b_mk,), dtype=np.float32)

    if _EV_G_R2 is not None:
        DataStructs.ConvertToNumpyArray(_EV_G_R2.GetFingerprint(mol), a_r2)
        DataStructs.ConvertToNumpyArray(_EV_G_R3.GetFingerprint(mol), a_r3)
        DataStructs.ConvertToNumpyArray(_EV_G_FC.GetFingerprint(mol), a_fc)
        DataStructs.ConvertToNumpyArray(_EV_G_PT.GetFingerprint(mol), a_pt)
    else:
        DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=b_r2), a_r2)
        DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=b_r3), a_r3)
        DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=b_fc, useFeatures=True), a_fc)
        DataStructs.ConvertToNumpyArray(Chem.RDKFingerprint(mol, maxPath=5, fpSize=b_pt), a_pt)
    DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), a_mk)

    fp = np.concatenate([a_r2, a_r3, a_fc, a_pt, a_mk])
    _, s_cls = _compute_mol_struct_vec(mol)
    s_idx = _STRUCT_OFFSETS_NP + s_cls.astype(np.int64)
    res = (fp, float(np.linalg.norm(fp)) + 1e-8, s_idx)
    if len(_FP_ST_CACHE) < 200_000:
        _FP_ST_CACHE[can_smi] = res
    return res


def decode_rev_selfies_ids_to_smiles(token_ids, id2tok, bos_idx, pad_idx, eos_idx, unk_idx):
    """Un-reverses BPE-SELFIES token IDs back to forward order, then decodes via sf.decoder()."""
    out = []
    for tid in token_ids:
        if tid == bos_idx or (unk_idx is not None and tid == unk_idx):
            continue
        if tid == eos_idx or tid == pad_idx:
            break
        out.append(id2tok[tid])
    if not out:
        return ""
    if CFG["REVERSE_TOKENS"]:
        out.reverse()
    return decode_selfies_str_cached("".join(out))


@torch.no_grad()
def evaluate_tf_and_fp(eval_model, loader, ce_criterion, pad_idx, use_amp, amp_dtype):
    eval_model.eval()
    tot_ce = tot_fp_cos = tot_fp_f1 = tot_ring_ok = 0.0
    tok_ok = tok_n = first_ok = n_mols = 0

    for spec7, prec, rmz, ion, ce, y, fp_true, ac_true, sc_true, _, _ in loader:
        spec7   = spec7.to(device, non_blocking=True)
        prec    = prec.to(device, non_blocking=True)
        rmz     = rmz.to(device, non_blocking=True)
        ion     = ion.to(device, non_blocking=True)
        ce      = ce.to(device, non_blocking=True)
        y       = y.to(device, non_blocking=True)
        fp_true = fp_true.to(device, non_blocking=True)
        sc_true = sc_true.to(device, non_blocking=True)

        max_len = max(2, int((y != pad_idx).sum(dim=1).max().item()))
        y_trim  = y[:, :max_len]
        y_in, y_tgt = y_trim[:, :-1], y_trim[:, 1:]

        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            logits, fp_logits, _, struct_logits = eval_model(spec7, prec, rmz, ion, ce, y_in)
        loss = ce_criterion(logits.float().reshape(-1, eval_model.vocab_size), y_tgt.reshape(-1))

        B = y.size(0)
        tot_ce += loss.item() * B
        preds = logits.argmax(dim=-1)
        valid = (y_tgt != pad_idx)
        tok_ok   += ((preds == y_tgt) & valid).sum().item()
        tok_n    += valid.sum().item()
        first_ok += (preds[:, 0] == y_tgt[:, 0]).sum().item()

        fp_p = torch.sigmoid(fp_logits.float())
        fp_t = fp_true.float()
        cos  = F.cosine_similarity(fp_p, fp_t, dim=-1).sum().item()
        pred_on = (fp_p >= 0.5).float()
        tp = (pred_on * fp_t).sum(dim=-1)
        f1 = (2.0 * tp / (pred_on.sum(dim=-1) + fp_t.sum(dim=-1) + 1e-8)).sum().item()

        ring_pred = struct_logits[:, :STRUCT_CLS_SPECS[0][1]].argmax(dim=-1)
        tot_ring_ok += (ring_pred == sc_true[:, 0]).sum().item()

        tot_fp_cos += cos
        tot_fp_f1  += f1
        n_mols     += B

    return {
        "loss":      tot_ce / max(1, n_mols),
        "tok_acc":   tok_ok / max(1, tok_n) * 100.0,
        "first_acc": first_ok / max(1, n_mols) * 100.0,
        "fp_cos":    tot_fp_cos / max(1, n_mols),
        "fp_f1":     tot_fp_f1 / max(1, n_mols),
        "ring_acc":  tot_ring_ok / max(1, n_mols) * 100.0,
    }


@torch.no_grad()
def evaluate_beam_with_mass_and_fp(
    eval_model, loader, ik14_lookup, smi_lookup, id2tok,
    bos_idx, pad_idx, eos_idx, unk_idx, use_amp, amp_dtype,
    beam_width=200, max_mols=512, print_samples=2, label="VAL", constrained=None,
):
    eval_model.eval()
    t0 = time.time()
    use_con  = CFG["CONSTRAINED_BEAM"] if constrained is None else bool(constrained)
    mb       = CFG["BEAM_MICRO_BATCH"]
    w_mass   = CFG["CAUCHY_W_MASS"]
    sig_min  = CFG["CAUCHY_SIGMA_MIN_DA"]
    sig_ppm  = CFG["CAUCHY_SIGMA_PPM"] * 1e-6
    w_cos    = CFG["FP_COS_RERANK_WEIGHT"]
    w_bll    = CFG["FP_BLL_RERANK_WEIGHT"]
    w_stll   = CFG["STRUCT_LL_RERANK_WEIGHT"]
    mass_tol = CFG["MASS_TOL_DA"]
    fp_top_n = CFG["FP_COMPUTE_TOP_N"]
    inv_d    = 1.0 / float(CFG["FP_DIM"])

    def _new_stats():
        return {"mrr25": 0.0, "t1": 0, "t5": 0, "t25": 0, "pool": 0}

    s_raw, s_mass, s_cos, s_bll = _new_stats(), _new_stats(), _new_stats(), _new_stats()
    valid_cands = total_cands = in_tol_sum = uniq_sum = 0
    evaluated = samples_shown = 0

    for spec7, prec, rmz, ion, ce, y, _, _, _, neutral_da, mol_ids in loader:
        if max_mols is not None and evaluated >= max_mols:
            break
        if max_mols is not None and evaluated + spec7.size(0) > max_mols:
            keep = max_mols - evaluated
            spec7, prec, rmz, ion, ce, neutral_da, mol_ids = (
                spec7[:keep], prec[:keep], rmz[:keep], ion[:keep], ce[:keep], neutral_da[:keep], mol_ids[:keep]
            )

        B_batch = spec7.size(0)
        for st in range(0, B_batch, mb):
            en = min(st + mb, B_batch)
            sp   = spec7[st:en].to(device, non_blocking=True)
            pr   = prec[st:en].to(device, non_blocking=True)
            rm   = rmz[st:en].to(device, non_blocking=True)
            io   = ion[st:en].to(device, non_blocking=True)
            ce_b = ce[st:en].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                seqs, scores, fp_probs, st_probs = eval_model.predict_beam(
                    sp, pr, rm, io, ce_b,
                    beam_width=beam_width,
                    max_gen_len=CFG["MAX_GEN_LEN"],
                    len_alpha=CFG["BEAM_LEN_ALPHA"],
                    constrained=use_con,
                    overshoot_tol_da=CFG["BEAM_OVERSHOOT_TOL_DA"],
                    overshoot_ppm=CFG["BEAM_OVERSHOOT_PPM"],
                    eos_tol_da=CFG["BEAM_EOS_TOL_DA"],
                    eos_tol_ppm=CFG["BEAM_EOS_TOL_PPM"],
                    eos_soft_penalty=CFG["BEAM_EOS_SOFT_PENALTY"],
                )

            seqs_cpu   = seqs.cpu().tolist()
            scores_cpu = scores.cpu().tolist()
            fp_cpu     = np.clip(fp_probs.cpu().numpy(), 1e-4, 1.0 - 1e-4)
            st_logp    = np.log(np.clip(st_probs.cpu().numpy(), 1e-4, 1.0))
            log_p      = np.log(fp_cpu)
            log_1mp    = np.log(1.0 - fp_cpu)
            log_diff   = log_p - log_1mp
            base_ll    = log_1mp.sum(axis=1)
            fp_norms   = np.linalg.norm(fp_cpu, axis=1) + 1e-8
            mws_cpu    = neutral_da[st:en].tolist()
            mids_cpu   = mol_ids[st:en].tolist()

            for i, m_id in enumerate(mids_cpu):
                true_ik14 = ik14_lookup[m_id]
                target_mw = float(mws_cpu[i])
                sigma_da  = max(sig_min, sig_ppm * target_mw)
                inv_sig   = 1.0 / sigma_da
                pred_fp   = fp_cpu[i]
                pred_norm = float(fp_norms[i])
                ld_i      = log_diff[i]
                bll_base  = float(base_ll[i])
                slp_i     = st_logp[i]

                uniq = {}
                for k_i in range(beam_width):
                    total_cands += 1
                    raw_smi = decode_rev_selfies_ids_to_smiles(
                        seqs_cpu[i][k_i], id2tok, bos_idx, pad_idx, eos_idx, unk_idx
                    )
                    if not raw_smi:
                        continue
                    parsed = parse_basic_cached(raw_smi)
                    if parsed is None:
                        continue
                    valid_cands += 1
                    ik14, can_smi, mw = parsed
                    sc = float(scores_cpu[i][k_i])
                    if ik14 not in uniq or sc > uniq[ik14][0]:
                        err = abs(mw - target_mw) if target_mw > 1.0 else 999.0
                        pen = math.log1p((err * inv_sig) ** 2)
                        uniq[ik14] = [sc, can_smi, mw, err, pen]

                uniq_sum += len(uniq)
                items = list(uniq.items())
                in_tol_sum += sum(1 for _, v in items if v[3] <= mass_tol)

                def _acc_stage(ranked_list, bucket):
                    rk = None
                    for idx_r, (ik, _) in enumerate(ranked_list, start=1):
                        if ik == true_ik14:
                            rk = idx_r
                            break
                    if rk is not None:
                        bucket["pool"] += 1
                        if rk <= 25:
                            bucket["mrr25"] += 1.0 / rk
                            bucket["t25"]   += 1
                        if rk <= 5: bucket["t5"] += 1
                        if rk == 1: bucket["t1"] += 1
                    return rk

                r1 = sorted(items, key=lambda kv: kv[1][0], reverse=True)
                _acc_stage(r1, s_raw)

                r2 = sorted(items, key=lambda kv: kv[1][0] - w_mass * kv[1][4], reverse=True)
                _acc_stage(r2, s_mass)

                scored_fp = []
                for idx_c, (ik, v) in enumerate(r2):
                    sc, can_smi, mw, err, pen = v
                    if err <= mass_tol or idx_c < fp_top_n:
                        fp_res = get_fp4096_and_struct_cached(can_smi)
                        if fp_res is not None:
                            c_fp, c_norm, s_idx = fp_res
                            f_cos  = float(np.dot(pred_fp, c_fp) / (pred_norm * c_norm))
                            f_bll  = float((np.dot(c_fp, ld_i) + bll_base) * inv_d * 10.0)
                            f_stll = float(slp_i[s_idx].mean())
                        else:
                            f_cos, f_bll, f_stll = 0.0, -5.0, -4.0
                    else:
                        f_cos, f_bll, f_stll = 0.0, -5.0, -4.0
                    scored_fp.append((ik, (sc, can_smi, mw, err, pen, f_cos, f_bll, f_stll)))

                r3 = sorted(scored_fp, key=lambda kv: kv[1][0] - w_mass * kv[1][4] + w_cos * kv[1][5], reverse=True)
                _acc_stage(r3, s_cos)

                r4 = sorted(
                    scored_fp,
                    key=lambda kv: kv[1][0] - w_mass * kv[1][4] + w_bll * kv[1][6] + w_stll * kv[1][7],
                    reverse=True,
                )
                rk4 = _acc_stage(r4, s_bll)

                if samples_shown < print_samples:
                    samples_shown += 1
                    print(
                        f"    [{label} Sample {samples_shown}] Target={target_mw:.4f} Da (sig={sigma_da*1000:.1f}mDa) | "
                        f"True: {smi_lookup[m_id]} | BLL_Rank={rk4}"
                    )
                    for r_i, (_, v) in enumerate(r4[:3], start=1):
                        print(
                            f"      Pred #{r_i} (MW={v[2]:.4f}, dM={v[3]*1000:.1f}mDa, "
                            f"FPcos={v[5]:.3f}, BLL={v[6]:.3f}, StLL={v[7]:.2f}): {v[1]}"
                        )

                evaluated += 1

    dt = time.time() - t0
    val_pct = valid_cands / max(1, total_cands) * 100.0
    avg_tol = in_tol_sum / max(1, evaluated)
    avg_unq = uniq_sum / max(1, evaluated)
    mode_s  = "CONSTR" if use_con else "FREE"

    def _fmt(tag, b):
        print(
            f"  [{label:<11} | {tag:<28}] MRR@25={b['mrr25']/max(1,evaluated):.4f} | "
            f"Top-1={b['t1']/max(1,evaluated)*100:5.2f}% | Top-5={b['t5']/max(1,evaluated)*100:5.2f}% | "
            f"Top-25={b['t25']/max(1,evaluated)*100:5.2f}% | Pool-{beam_width}={b['pool']/max(1,evaluated)*100:5.2f}%"
        )

    print(
        f"  --- {label} BEAM-{beam_width} [{mode_s}] (n={evaluated:,} in {dt:.1f}s | RDKitValid={val_pct:.1f}% | "
        f"AvgUniq={avg_unq:.1f} | AvgIn±50mDa={avg_tol:.1f}) ---"
    )
    _fmt("1. Pure Beam Dedup", s_raw)
    _fmt("2. + PPM Cauchy Mass", s_mass)
    _fmt("3. + Mass + FP-4096 Cosine", s_cos)
    _fmt("4. + Mass + FP-4096 BLL+St ★", s_bll)
    return {
        "mrr25_raw":   s_raw["mrr25"]  / max(1, evaluated),
        "mrr25_mass":  s_mass["mrr25"] / max(1, evaluated),
        "mrr25_cos":   s_cos["mrr25"]  / max(1, evaluated),
        "mrr25_bll":   s_bll["mrr25"]  / max(1, evaluated),
        "pool":        s_bll["pool"]   / max(1, evaluated) * 100.0,
        "avg_in_tol":  avg_tol,
        "rdkit_valid": val_pct,
    }


def _expand_enc_pack(enc_pack, mult):
    return {k: v.repeat_interleave(mult, dim=0) for k, v in enc_pack.items()}


# ==============================================================================
# [9/9] MAIN PIPELINE: ZERO-LEAKAGE SPLIT, BPE-SELFIES, STAGE-1 MLE & STAGE-2 DPO
# ==============================================================================
def main():
    for k, v in CFG.items():
        print(f"  {k:<28}: {v}")

    # --------------------------------------------------------------------------
    # 1. Load Data, Hold Out enveda-np-examples, Build Leak-Free inchikey14 Splits
    # --------------------------------------------------------------------------
    t0 = time.time()
    raw_df = pd.read_parquet(CFG["TRAIN_PARQUET_PATH"])
    print(f"\n[LOAD] Loaded train.parquet: {len(raw_df):,} rows | Columns: {list(raw_df.columns)}")

    raw_df = raw_df[
        (raw_df["precursor_mz"].notna())
        & (raw_df["precursor_mz"] > 0)
        & (raw_df["precursor_mz"] < CFG["MAX_PRECURSOR_MZ"])
        & (raw_df["normalized_smiles"].notna())
    ].reset_index(drop=True)
    print(f"[FILTER] After precursor_mz < {CFG['MAX_PRECURSOR_MZ']:.0f} & non-null SMILES: {len(raw_df):,} rows")

    if "inchikey14" in raw_df.columns and raw_df["inchikey14"].notna().all():
        raw_df["inchikey14"] = raw_df["inchikey14"].astype(str).str[:14]
    elif "inchikey" in raw_df.columns and raw_df["inchikey"].notna().all():
        raw_df["inchikey14"] = raw_df["inchikey"].astype(str).str[:14]
    else:
        print("[INFO] Computing inchikey14 from unique normalized_smiles via RDKit...")
        smi_to_ik14 = {}
        for smi in raw_df["normalized_smiles"].unique():
            mol = Chem.MolFromSmiles(smi)
            smi_to_ik14[smi] = MolToInchiKey(mol)[:14] if mol is not None else smi
        raw_df["inchikey14"] = raw_df["normalized_smiles"].map(smi_to_ik14)

    SOURCE_COL = None
    target_np_str = CFG["HOLD_OUT_NP_SOURCE"].lower()
    for cand in [
        "ingest_lib", "source", "library", "dataset", "dataset_name",
        "library_name", "spectrum_source", "data_source", "origin",
    ]:
        if cand in raw_df.columns:
            SOURCE_COL = cand
            break
    if SOURCE_COL is None:
        for col in raw_df.columns:
            if raw_df[col].dtype == object or str(raw_df[col].dtype).startswith("category") or str(raw_df[col].dtype) == "string":
                sample_vals = raw_df[col].dropna().astype(str).unique()[:200]
                if any("enveda-np" in v.lower() or "enveda-180" in v.lower() for v in sample_vals):
                    SOURCE_COL = col
                    break

    print(f"[INFO] Detected source column: {SOURCE_COL}")
    if SOURCE_COL is not None:
        print(f"[INFO] Source distribution: {raw_df[SOURCE_COL].value_counts().head(12).to_dict()}")
        np_mask = raw_df[SOURCE_COL].astype(str).str.lower().str.contains(target_np_str, regex=False)
        np_proxy_df = raw_df[np_mask].reset_index(drop=True)
        np_ik14_set = set(np_proxy_df["inchikey14"].unique())
        pool_df = raw_df[~raw_df["inchikey14"].isin(np_ik14_set)].reset_index(drop=True)
    else:
        np_proxy_df = raw_df.iloc[:0].copy()
        np_ik14_set = set()
        pool_df = raw_df.copy()

    del raw_df
    gc.collect()

    if CFG["FAST_DEV_RUN"]:
        uniq_iks = pool_df["inchikey14"].unique()
        rng = np.random.RandomState(SPLIT_SEED)
        keep_iks = set(rng.choice(uniq_iks, size=int(len(uniq_iks) * CFG["DEV_MOL_FRAC"]), replace=False))
        pool_df = pool_df[pool_df["inchikey14"].isin(keep_iks)].reset_index(drop=True)
        print(f"[FAST_DEV_RUN] Subsampled pool to {len(keep_iks):,} unique molecules ({len(pool_df):,} spectra)")

    gss = GroupShuffleSplit(n_splits=1, test_size=CFG["VAL_SIZE"], random_state=SPLIT_SEED)
    train_idx, val_idx = next(gss.split(pool_df, groups=pool_df["inchikey14"]))
    train_df = pool_df.iloc[train_idx].reset_index(drop=True)
    val_df   = pool_df.iloc[val_idx].reset_index(drop=True)

    del pool_df, train_idx, val_idx
    gc.collect()

    tr_iks = set(train_df["inchikey14"].unique())
    va_iks = set(val_df["inchikey14"].unique())
    assert len(tr_iks & va_iks) == 0, "LEAKAGE DETECTED between Train and Val!"
    assert len(tr_iks & np_ik14_set) == 0, "LEAKAGE DETECTED between Train and NP Proxy!"
    assert len(va_iks & np_ik14_set) == 0, "LEAKAGE DETECTED between Val and NP Proxy!"

    print("\n" + "=" * 108)
    print("[ZERO-LEAKAGE SPLIT AUDIT]")
    print(f"  TRAIN     : {len(train_df):>9,} spectra | {len(tr_iks):>7,} unique inchikey14 | Avg {len(train_df)/max(1,len(tr_iks)):.2f} spec/mol")
    print(f"  VAL       : {len(val_df):>9,} spectra | {len(va_iks):>7,} unique inchikey14 | Avg {len(val_df)/max(1,len(va_iks)):.2f} spec/mol")
    print(f"  NP-PROXY  : {len(np_proxy_df):>9,} spectra | {len(np_ik14_set):>7,} unique inchikey14 | Avg {len(np_proxy_df)/max(1,len(np_ik14_set)):.2f} spec/mol")
    print(f"  Overlaps  : Train∩Val={len(tr_iks & va_iks)} | Train∩NP={len(tr_iks & np_ik14_set)} | Val∩NP={len(va_iks & np_ik14_set)} [OK]")
    print(f"  Elapsed   : {time.time() - t0:.1f}s")
    print("=" * 108)

    # --------------------------------------------------------------------------
    # 2. Build Unique Molecule Tables, Convert SMILES -> SELFIES & Fit/Load BPE
    # --------------------------------------------------------------------------
    def build_unique_mol_table(df, split_name):
        cols = ["inchikey14", "normalized_smiles"] + ([SOURCE_COL] if SOURCE_COL is not None else [])
        uniq_df = df[cols].drop_duplicates(subset=["inchikey14"], keep="first").reset_index(drop=True)
        if SOURCE_COL is not None and len(df) > 0:
            is_non_e180 = df[SOURCE_COL].astype(str).str.lower() != "enveda-180"
            exp_iks = set(df.loc[is_non_e180, "inchikey14"].unique())
            uniq_df["is_enveda180_only"] = ~uniq_df["inchikey14"].isin(exp_iks)
        else:
            uniq_df["is_enveda180_only"] = False

        sf_list = convert_smiles_list_to_selfies_parallel(uniq_df["normalized_smiles"].tolist(), split_name)
        keep_mask = [s is not None for s in sf_list]
        if not all(keep_mask):
            uniq_df = uniq_df[keep_mask].reset_index(drop=True)
            sf_list = [s for s in sf_list if s is not None]
        return uniq_df, sf_list

    train_mols_df, train_selfies_list = build_unique_mol_table(train_df, "TRAIN")
    val_mols_df,   val_selfies_list   = build_unique_mol_table(val_df,   "VAL")
    if len(np_proxy_df) > 0:
        np_mols_df, np_selfies_list = build_unique_mol_table(np_proxy_df, "NP-PROXY")
    else:
        np_mols_df, np_selfies_list = pd.DataFrame(), []

    if CFG["RESUME_STAGE1_CKPT"] and os.path.exists(CFG["RESUME_STAGE1_CKPT"]):
        _res_peek = torch.load(CFG["RESUME_STAGE1_CKPT"], map_location="cpu", weights_only=False)
        if "selfies_tokenizer_payload" in _res_peek:
            Selfies_Tokenizer = SelfiesBPETokenizer.from_payload(_res_peek["selfies_tokenizer_payload"])
            print(f"[BPE-SELFIES] Loaded exact tokenizer embedded in '{CFG['RESUME_STAGE1_CKPT']}' (vocab={len(Selfies_Tokenizer):,})")
        else:
            Selfies_Tokenizer = SelfiesBPETokenizer.load(CFG["SELFIES_VOCAB_PATH"] or CFG["SAVED_SELFIES_VOCAB_PATH"])
        del _res_peek
    elif CFG["SELFIES_VOCAB_PATH"] is not None:
        Selfies_Tokenizer = SelfiesBPETokenizer.load(CFG["SELFIES_VOCAB_PATH"])
    else:
        Selfies_Tokenizer = SelfiesBPETokenizer(pretok_mode=CFG["BPE_PRETOK_MODE"]).fit(
            train_selfies_list,
            vocab_size=CFG["BPE_VOCAB_SIZE"],
            min_frequency=CFG["BPE_MIN_FREQ"],
            pretok_mode=CFG["BPE_PRETOK_MODE"],
            verbose=True,
        )
        Selfies_Tokenizer.save(CFG["SAVED_SELFIES_VOCAB_PATH"])

    BOS_IDX = Selfies_Tokenizer.BOS_IDX
    PAD_IDX = Selfies_Tokenizer.PAD_IDX
    EOS_IDX = Selfies_Tokenizer.EOS_IDX
    UNK_IDX = Selfies_Tokenizer.UNK_IDX
    CFG["BOS_IDX"], CFG["PAD_IDX"], CFG["EOS_IDX"], CFG["UNK_IDX"] = BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX
    id2tok = Selfies_Tokenizer.build_id2tok()

    def encode_selfies_table(selfies_list, mols_df, tokenizer, max_len, split_name):
        t_enc = time.time()
        N = len(selfies_list)
        tensor = torch.full((N, max_len), PAD_IDX, dtype=torch.int16)
        if N == 0:
            return tensor
        batch_ids = tokenizer.encode_selfies_batch_to_ids(selfies_list)
        max_content = max_len - 2
        truncated = 0
        for i, ids in enumerate(batch_ids):
            if len(ids) > max_content:
                ids = ids[:max_content]
                truncated += 1
            rev_ids = ids[::-1] if CFG["REVERSE_TOKENS"] else ids
            tensor[i, 0] = BOS_IDX
            if rev_ids:
                tensor[i, 1 : 1 + len(rev_ids)] = torch.tensor(rev_ids, dtype=torch.int16)
            tensor[i, 1 + len(rev_ids)] = EOS_IDX

        lens = (tensor != PAD_IDX).sum(dim=1).float()
        unk_n = int((tensor == UNK_IDX).sum().item())
        e180_pct = mols_df["is_enveda180_only"].mean() * 100.0 if len(mols_df) > 0 else 0.0
        assert int(tensor.max().item()) < len(tokenizer), "Token ID out of vocab range!"
        print(
            f"[BPE-REV-ENC| {split_name:<8}] {N:>7,} unique mols in {time.time()-t_enc:5.1f}s | "
            f"AvgLen={lens.mean():.1f} | P99={torch.quantile(lens, 0.99):.0f}/{max_len} | "
            f"Trunc={truncated:,} | UNK={unk_n:,} | E180-only={e180_pct:4.1f}%"
        )
        return tensor

    y_train_mol_tokens = encode_selfies_table(train_selfies_list, train_mols_df, Selfies_Tokenizer, CFG["MAX_SELFIES_LEN"], "TRAIN")
    y_val_mol_tokens   = encode_selfies_table(val_selfies_list,   val_mols_df,   Selfies_Tokenizer, CFG["MAX_SELFIES_LEN"], "VAL")
    y_np_mol_tokens    = encode_selfies_table(np_selfies_list,    np_mols_df,    Selfies_Tokenizer, CFG["MAX_SELFIES_LEN"], "NP-PROXY")

    # Quick 500-molecule RDKit round-trip integrity audit on TRAIN
    n_rt = min(500, len(train_mols_df))
    rt_valid = rt_match = 0
    for i in range(n_rt):
        rec_smi = decode_rev_selfies_ids_to_smiles(
            y_train_mol_tokens[i].tolist(), id2tok, BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX
        )
        parsed = parse_basic_cached(rec_smi)
        if parsed is not None:
            rt_valid += 1
            if parsed[0] == train_mols_df["inchikey14"].iloc[i]:
                rt_match += 1
    print(f"[REV ROUND-TRIP AUDIT | n={n_rt}] RDKitValid={rt_valid/max(1,n_rt)*100:.2f}% | InChIKey14 Match={rt_match/max(1,n_rt)*100:.2f}%")

    del train_selfies_list, val_selfies_list, np_selfies_list
    gc.collect()

    def attach_mol_idx(spec_df, mols_df):
        if len(spec_df) == 0 or len(mols_df) == 0:
            return spec_df.iloc[:0].copy()
        ik_to_idx = {ik: i for i, ik in enumerate(mols_df["inchikey14"].tolist())}
        spec_df = spec_df[spec_df["inchikey14"].isin(ik_to_idx)].reset_index(drop=True)
        spec_df["mol_idx"] = spec_df["inchikey14"].map(ik_to_idx).astype(np.int32)
        return spec_df

    train_df    = attach_mol_idx(train_df, train_mols_df)
    val_df      = attach_mol_idx(val_df, val_mols_df)
    np_proxy_df = attach_mol_idx(np_proxy_df, np_mols_df)

    # --------------------------------------------------------------------------
    # 3. Precompute 4,096-Bit Fingerprints, Atom/Ring Counts & Struct Labels
    # --------------------------------------------------------------------------
    train_fp_packed, train_atom_counts, train_struct_cls, train_exact_mws = build_unique_mol_fingerprints(train_mols_df, "TRAIN")
    val_fp_packed,   val_atom_counts,   val_struct_cls,   val_exact_mws   = build_unique_mol_fingerprints(val_mols_df,   "VAL")
    np_fp_packed,    np_atom_counts,    np_struct_cls,    np_exact_mws    = build_unique_mol_fingerprints(np_mols_df,    "NP-PROXY")

    # --------------------------------------------------------------------------
    # 4. Build Exact State-Aware [4, V] SELFIES Token Physics Table
    # --------------------------------------------------------------------------
    token_physics = build_reversed_selfies_token_physics_table(
        id2tok, y_train_mol_tokens, train_exact_mws,
        BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX,
        y_val_rev_toks=y_val_mol_tokens, val_mws=val_exact_mws, run_device=device,
    )

    # --------------------------------------------------------------------------
    # 5. Build RAM-Lean 76-Peak Spectral Tensors
    # --------------------------------------------------------------------------
    train_data = build_v55_spectral_tensors(train_df, "TRAIN")
    val_data   = build_v55_spectral_tensors(val_df,   "VAL")
    np_data    = build_v55_spectral_tensors(np_proxy_df, "NP-PROXY") if len(np_proxy_df) > 0 else None

    val_smi_list    = val_mols_df["normalized_smiles"].tolist()
    val_ik14_list   = val_mols_df["inchikey14"].tolist()
    np_smi_list     = np_mols_df["normalized_smiles"].tolist() if len(np_mols_df) > 0 else []
    np_ik14_list    = np_mols_df["inchikey14"].tolist() if len(np_mols_df) > 0 else []
    train_smi_list  = train_mols_df["normalized_smiles"].tolist()
    train_ik14_list = train_mols_df["inchikey14"].tolist()
    train_is_e180   = train_mols_df["is_enveda180_only"].to_numpy(dtype=bool)

    del train_df, val_df, np_proxy_df
    gc.collect()

    # --------------------------------------------------------------------------
    # 6. Precompute Randomized SELFIES Variants & Construct Loaders
    # --------------------------------------------------------------------------
    y_train_variants, y_train_var_lens = precompute_randomized_selfies_variants(
        train_smi_list, y_train_mol_tokens, Selfies_Tokenizer,
        num_rand=CFG["NUM_RAND_VARIANTS"],
        max_len=CFG["MAX_SELFIES_LEN"],
    )
    train_loader = DomainBalancedCrossPolLoader(
        train_data, y_train_variants, y_train_var_lens,
        train_fp_packed, train_atom_counts, train_struct_cls, train_is_e180,
        batch_size=CFG["BATCH_SIZE"],
        sampling_mode=CFG["SAMPLING_MODE"],
        exp_sqrt_max=CFG["EXP_SQRT_MAX_REPEATS"],
        e180_max=CFG["ENVEDA180_MAX_REPEATS"],
        rand_selfies_prob=CFG["RAND_SELFIES_PROB"],
        pack2_prob=CFG["MULTI_SPEC_PACK_2_PROB"],
        pack3_prob=CFG["MULTI_SPEC_PACK_3_PROB"],
        drop_last=True,
    )

    val_dataset        = MoleculeEvalDataset(val_data, y_val_mol_tokens, val_fp_packed, val_atom_counts, val_struct_cls, pack_mode="single")
    np_dataset_single  = MoleculeEvalDataset(np_data, y_np_mol_tokens, np_fp_packed, np_atom_counts, np_struct_cls, pack_mode="single") if np_data is not None and len(np_mols_df) > 0 else None
    np_dataset_multice = MoleculeEvalDataset(np_data, y_np_mol_tokens, np_fp_packed, np_atom_counts, np_struct_cls, pack_mode="same_adduct", max_pack=3) if np_data is not None and len(np_mols_df) > 0 else None
    np_dataset_xpol    = MoleculeEvalDataset(np_data, y_np_mol_tokens, np_fp_packed, np_atom_counts, np_struct_cls, pack_mode="cross_polarity", max_pack=3) if np_data is not None and len(np_mols_df) > 0 else None

    use_pin = (device.type == "cuda")
    val_loader        = DataLoader(val_dataset, batch_size=256, shuffle=False, num_workers=2, pin_memory=use_pin)
    np_loader_single  = DataLoader(np_dataset_single,  batch_size=128, shuffle=False, num_workers=0, pin_memory=use_pin) if np_dataset_single is not None else None
    np_loader_multice = DataLoader(np_dataset_multice, batch_size=128, shuffle=False, num_workers=0, pin_memory=use_pin) if np_dataset_multice is not None else None
    np_loader_xpol    = DataLoader(np_dataset_xpol,    batch_size=128, shuffle=False, num_workers=0, pin_memory=use_pin) if np_dataset_xpol is not None else None

    # --------------------------------------------------------------------------
    # 7. Instantiate v5.5 BPE-SELFIES Model + Optional Encoder Warm-Start
    # --------------------------------------------------------------------------
    model = SpectralMCTTransformerV56SelfiesReversed(
        vocab_size=len(Selfies_Tokenizer),
        tok_physics_dict=token_physics,
        fp_dim=CFG["FP_DIM"],
        atom_dim=CFG["ATOM_COUNT_DIM"],
        struct_cls_dim=CFG["STRUCT_CLS_DIM"],
        d_model=CFG["D_MODEL"],
        n_heads=CFG["N_HEADS"],
        enc_layers=CFG["ENC_LAYERS"],
        dec_layers=CFG["DEC_LAYERS"],
        ffn_dim=CFG["FFN_DIM"],
        enc_dropout=CFG["ENC_DROPOUT"],
        dec_dropout=CFG["DEC_DROPOUT"],
        mass_freqs=CFG["MASS_FREQS"],
        pair_freqs=CFG["PAIR_FREQS"],
        pair_hidden=CFG["PAIR_HIDDEN"],
        countdown_freqs=CFG["COUNTDOWN_FREQS"],
        spot_freqs=CFG["SPOT_FREQS"],
        spot_hidden=CFG["SPOT_HIDDEN"],
        prefix_noise_std=CFG["PREFIX_NOISE_STD"],
        prefix_drop_prob=CFG["PREFIX_DROP_PROB"],
        countdown_noise_da=CFG["COUNTDOWN_NOISE_DA"],
        bos_idx=BOS_IDX, pad_idx=PAD_IDX, eos_idx=EOS_IDX, unk_idx=UNK_IDX,
        max_len=CFG["MAX_SELFIES_LEN"],
    ).to(device)

    print("[FRESH INIT] Training 100% from scratch (no Forward SELFIES checkpoint loaded; MODEL_SEED=3042).")

    ema_helper = ModelEMA(model, decay=CFG["EMA_DECAY"])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[MODEL] SpectralMCTTransformerV56SelfiesReversed | Vocab={len(Selfies_Tokenizer):,} | "
        f"Enc=5L/80tok | FP=4096b | StructCls=46 | Params={n_params:,} | EMA={CFG['EMA_DECAY']}"
    )

    # --------------------------------------------------------------------------
    # 8. Stage 1: Clean 2-Phase MLE + Canonical Cooldown
    # --------------------------------------------------------------------------
    use_amp = (device.type == "cuda")
    has_native_bf16 = use_amp and (torch.cuda.get_device_capability()[0] >= 8)
    amp_dtype = torch.bfloat16 if has_native_bf16 else torch.float16
    scaler    = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    bit_shifts = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.uint8, device=device)

    def unpack_fp_gpu(packed_u8, fp_dim):
        bits = ((packed_u8.unsqueeze(-1) >> bit_shifts) & 1).reshape(packed_u8.size(0), -1)
        return bits[:, :fp_dim].float()

    ce_criterion   = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=CFG["LABEL_SMOOTHING"])
    fp_criterion   = nn.BCEWithLogitsLoss()
    atom_criterion = nn.SmoothL1Loss()

    tok_payload = Selfies_Tokenizer.to_payload()

    if CFG["RUN_STAGE1"] and not CFG["RESUME_STAGE1_CKPT"]:
        max_lrs = CFG["MAX_LR"]

        def _build_stage1_optimizer(lr_mult=1.0):
            try:
                return torch.optim.AdamW(
                    model.parameters(), lr=CFG["MAX_LR"] * lr_mult, weight_decay=CFG["WEIGHT_DECAY"],
                    betas=(0.9, CFG["ADAM_BETA2"]), fused=(device.type == "cuda"),
                )
            except Exception:
                return torch.optim.AdamW(
                    model.parameters(), lr=CFG["MAX_LR"] * lr_mult, weight_decay=CFG["WEIGHT_DECAY"],
                    betas=(0.9, CFG["ADAM_BETA2"]),
                )

        optimizer = _build_stage1_optimizer(lr_mult=1.0)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=max_lrs, epochs=CFG["MAIN_EPOCHS"],
            steps_per_epoch=len(train_loader), pct_start=CFG["WARMUP_PCT"],
        )
        n_rollbacks = 0

        best_val_loss = float("inf")

        print("\n" + "=" * 114)
        print(
            f"[STAGE 1 START: v5.6-Turbo REVERSED BPE-SELFIES] Vocab={len(Selfies_Tokenizer):,} ({Selfies_Tokenizer.pretok_mode}) | Enc=5L/76p(80tok) + FP=4096b + "
            f"StructCls=46 | Main={CFG['MAIN_EPOCHS']}ep + Cooldown={CFG['COOLDOWN_EPOCHS']}ep | "
            f"AMP={amp_dtype if use_amp else 'FP32'} | BS={CFG['BATCH_SIZE']} | EMA={CFG['EMA_DECAY']}"
        )
        print("=" * 114)

        last_val_loss = float("inf")
        prev_scale = scaler.get_scale() if scaler.is_enabled() else 1.0
        for epoch in range(1, CFG["TOTAL_EPOCHS"] + 1):
            if epoch == CFG["MAIN_EPOCHS"] + 1 and CFG["COOLDOWN_EPOCHS"] > 0:
                # Ensure Phase 2 Cooldown always starts from the best Stage-1 checkpoint if recent epochs drifted
                if os.path.exists(CFG["STAGE1_CKPT_PATH"]) and last_val_loss > best_val_loss + 0.03:
                    _cd_ck = torch.load(CFG["STAGE1_CKPT_PATH"], map_location=device, weights_only=False)
                    model.load_state_dict(_cd_ck["model_state_dict"])
                    ema_helper.copy_from(model)
                    print(f"  >>> [COOLDOWN RESTORE] Reloaded best Stage-1 weights (Ep {_cd_ck['epoch']}, ValLoss={_cd_ck['val_loss']:.4f}) before Cooldown.")
                print("\n" + "#" * 114)
                print(
                    f"[PHASE 2: GENTLE CANONICAL REVERSED SELFIES COOLDOWN] Epochs {epoch}..{CFG['TOTAL_EPOCHS']} | "
                    f"RAND_SELFIES {CFG['RAND_SELFIES_PROB']:.2f} -> 0.00 | FIRST_TOK_W 0.00 -> {CFG['FIRST_TOK_WEIGHT_COOLDOWN']:.2f} | "
                    f"LR={CFG['COOLDOWN_LR']:.1e} -> 5e-6 | AugScale={CFG['COOLDOWN_AUG_SCALE']:.0%}"
                )
                print("#" * 114)
                train_loader.rand_selfies_prob = 0.0
                for pg in optimizer.param_groups:
                    pg["lr"] = CFG["COOLDOWN_LR"]
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=CFG["COOLDOWN_EPOCHS"] * len(train_loader), eta_min=5e-6,
                )

            in_cooldown = (epoch > CFG["MAIN_EPOCHS"])
            first_w     = CFG["FIRST_TOK_WEIGHT_COOLDOWN"] if in_cooldown else CFG["FIRST_TOK_WEIGHT_MAIN"]
            aug_scale   = CFG["COOLDOWN_AUG_SCALE"] if in_cooldown else 1.0

            model.train()
            t_ep = time.time()
            run_ce_gpu = torch.zeros((), device=device)
            run_fp_gpu = torch.zeros((), device=device)
            run_st_gpu = torch.zeros((), device=device)
            run_mols = 0
            avg_trim = 0.0
            skipped_steps = 0

            for step, batch in enumerate(train_loader, start=1):
                (
                    spec4_a, spec4_b, spec4_c, pack_k,
                    prec_a, prec_b, prec_c,
                    rmz_a,
                    ion_a, ion_b, ion_c,
                    ce_a, ce_b, ce_c,
                    y_trim, fp_u8, ac_tgt, sc_tgt, max_b_len,
                ) = batch

                spec4_a = spec4_a.to(device, non_blocking=True)
                spec4_b = spec4_b.to(device, non_blocking=True)
                spec4_c = spec4_c.to(device, non_blocking=True)
                pack_k  = pack_k.to(device, non_blocking=True)
                prec_a  = prec_a.to(device, non_blocking=True)
                prec_b  = prec_b.to(device, non_blocking=True)
                prec_c  = prec_c.to(device, non_blocking=True)
                rmz_a   = rmz_a.to(device, non_blocking=True)
                ion_a   = ion_a.to(device, non_blocking=True)
                ion_b   = ion_b.to(device, non_blocking=True)
                ion_c   = ion_c.to(device, non_blocking=True)
                ce_a    = ce_a.to(device, non_blocking=True)
                ce_b    = ce_b.to(device, non_blocking=True)
                ce_c    = ce_c.to(device, non_blocking=True)
                y_trim  = y_trim.to(device, non_blocking=True)
                fp_tgt  = unpack_fp_gpu(fp_u8.to(device, non_blocking=True), CFG["FP_DIM"])
                ac_tgt  = ac_tgt.to(device, non_blocking=True)
                sc_tgt  = sc_tgt.to(device, non_blocking=True)

                spec_in, ion_in, ce_in = apply_gpu_cross_polarity_pack_and_jitter(
                    spec4_a, spec4_b, spec4_c, pack_k,
                    prec_a, prec_b, prec_c,
                    ion_a, ion_b, ion_c,
                    ce_a, ce_b, ce_c,
                    aug_scale=aug_scale,
                )

                y_in, y_tgt = y_trim[:, :-1], y_trim[:, 1:]
                avg_trim += max_b_len
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    logits, fp_logits, atom_preds, struct_logits = model(
                        spec_in, prec_a, rmz_a, ion_in, ce_in, y_in
                    )

                with torch.amp.autocast("cuda", enabled=False):
                    logits_f = logits.float()
                    fp_f     = fp_logits.float()
                    ac_f     = atom_preds.float()
                    st_f     = struct_logits.float()
                    ce_loss  = ce_criterion(logits_f.reshape(-1, model.vocab_size), y_tgt.reshape(-1))
                    fp_bce   = fp_criterion(fp_f, fp_tgt.float())
                    fp_cos_l = 1.0 - F.cosine_similarity(torch.sigmoid(fp_f), fp_tgt.float(), dim=-1).mean()
                    ac_loss  = atom_criterion(ac_f, ac_tgt.float())
                    st_loss  = compute_struct_cls_loss(st_f, sc_tgt)

                    loss = (
                        ce_loss
                        + CFG["FP_BCE_WEIGHT"] * fp_bce
                        + CFG["FP_COS_WEIGHT"] * fp_cos_l
                        + CFG["ATOM_LOSS_WEIGHT"] * ac_loss
                        + CFG["STRUCT_CLS_WEIGHT"] * st_loss
                    )
                    if first_w > 0.0:
                        loss = loss + first_w * ce_criterion(logits_f[:, 0, :], y_tgt[:, 0])

                # Zero forward-backward sync stall: GradScaler handles NaN/Inf gradients natively inside scaler.step()!
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["GRAD_CLIP"])
                scale_before = prev_scale
                scaler.step(optimizer)
                scaler.update()
                scale_after = scaler.get_scale() if scaler.is_enabled() else 1.0

                # Strict did_step guard (never treat 0.0 >= 0.0 as a valid step!) + GradScaler floor
                did_step = (not scaler.is_enabled()) or (scale_before > 0.0 and scale_after >= scale_before)
                if scaler.is_enabled() and scale_after < CFG["MIN_GRAD_SCALER_SCALE"]:
                    scaler.update(new_scale=float(CFG["MIN_GRAD_SCALER_SCALE"]))
                    scale_after = float(CFG["MIN_GRAD_SCALER_SCALE"])
                prev_scale = scale_after

                if did_step:
                    scheduler.step()
                    if epoch >= CFG["EMA_START_EPOCH"]:
                        ema_helper.update(model)
                else:
                    skipped_steps += 1

                B = y_trim.size(0)
                run_ce_gpu += ce_loss.detach() * B
                run_fp_gpu += fp_bce.detach() * B
                run_st_gpu += st_loss.detach() * B
                run_mols   += B

                if step % CFG["LOG_INTERVAL"] == 0 or step == len(train_loader):
                    dt = time.time() - t_ep
                    eff_cd = float(1.25 * math.tanh(model.cd_gate.item()))
                    sc_str = f"{scaler.get_scale():.0f}" if scaler.is_enabled() else "BF16"
                    print(
                        f"  Ep {epoch:02d} [{step:>4}/{len(train_loader)}] | "
                        f"CE={run_ce_gpu.item()/run_mols:.4f} | FP={run_fp_gpu.item()/run_mols:.4f} | "
                        f"StCE={run_st_gpu.item()/run_mols:.4f} | Trim={avg_trim/step:.1f} | "
                        f"CDGate={eff_cd:.3f} | Skip={skipped_steps} | Sc={sc_str} | "
                        f"LR={scheduler.get_last_lr()[-1]:.2e} | {run_mols/max(dt,1e-6):,.0f} mol/s"
                    )

            if epoch < CFG["EMA_START_EPOCH"]:
                ema_helper.copy_from(model)

            eval_net = ema_helper.ema
            val_m = evaluate_tf_and_fp(eval_net, val_loader, ce_criterion, PAD_IDX, use_amp, amp_dtype)
            ep_time = time.time() - t_ep
            tr_ce = run_ce_gpu.item() / max(1, run_mols)
            tag_p   = "COOLDOWN" if in_cooldown else "MAIN"
            ema_tag = "EMA" if epoch >= CFG["EMA_START_EPOCH"] else "RAW"
            print(
                f"\n[EPOCH {epoch:02d} ({tag_p}/{ema_tag}) | {ep_time:.1f}s | AvgTrim={avg_trim/len(train_loader):.1f}] "
                f"TrainCE={tr_ce:.4f} | ValLoss={val_m['loss']:.4f} | "
                f"ValTokAcc={val_m['tok_acc']:.2f}% | Val1stTok={val_m['first_acc']:.2f}% | "
                f"ValFP4096_Cos={val_m['fp_cos']:.4f} | ValFP4096_F1={val_m['fp_f1']:.4f} | RingAcc={val_m['ring_acc']:.2f}%"
            )

            last_val_loss = val_m["loss"]
            if math.isfinite(val_m["loss"]) and val_m["loss"] < best_val_loss:
                best_val_loss = val_m["loss"]
                torch.save({
                    "epoch": epoch,
                    "stage": "stage1_rev_selfies_mle",
                    "representation": "bpe_selfies_reversed",
                    "is_reversed": True,
                    "rev_mode": "token",
                    "model_state_dict": eval_net.state_dict(),
                    "is_ema": (epoch >= CFG["EMA_START_EPOCH"]),
                    "val_loss": best_val_loss,
                    "val_fp_cos": val_m["fp_cos"],
                    "val_ring_acc": val_m["ring_acc"],
                    "cfg": CFG,
                    "vocab_size": len(Selfies_Tokenizer),
                    "selfies_tokenizer_payload": tok_payload,
                }, CFG["STAGE1_CKPT_PATH"])
                print(
                    f"  >>> [SAVED BEST STAGE-1 ({ema_tag})] '{CFG['STAGE1_CKPT_PATH']}' "
                    f"(ValLoss={best_val_loss:.4f} | FP4096_Cos={val_m['fp_cos']:.4f})"
                )
            elif (
                (not in_cooldown)
                and os.path.exists(CFG["STAGE1_CKPT_PATH"])
                and n_rollbacks < CFG["MAX_ROLLBACKS"]
                and (not math.isfinite(val_m["loss"]) or val_m["loss"] > best_val_loss + CFG["SPIKE_ROLLBACK_DELTA"])
            ):
                n_rollbacks += 1
                rb_ck = torch.load(CFG["STAGE1_CKPT_PATH"], map_location=device, weights_only=False)
                model.load_state_dict(rb_ck["model_state_dict"])
                ema_helper.copy_from(model)
                cur_lr = max(CFG["COOLDOWN_LR"], scheduler.get_last_lr()[-1] * CFG["SPIKE_ROLLBACK_LR_MULT"])
                rem_steps = max(1, (CFG["MAIN_EPOCHS"] - epoch) * len(train_loader))
                optimizer = _build_stage1_optimizer(lr_mult=cur_lr / CFG["MAX_LR"])
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=rem_steps, eta_min=CFG["COOLDOWN_LR"])
                if scaler.is_enabled():
                    scaler.update(new_scale=16384.0)
                    prev_scale = 16384.0
                print(
                    f"  !!! [SPIKE-ROLLBACK #{n_rollbacks}] ValLoss={val_m['loss']:.4f} exceeded Best={best_val_loss:.4f} "
                    f"+ {CFG['SPIKE_ROLLBACK_DELTA']:.2f} -> Restored Ep {rb_ck['epoch']} EMA weights, reset AdamW & "
                    f"set Cosine LR={cur_lr:.2e} for remaining {CFG['MAIN_EPOCHS'] - epoch} main epochs!"
                )

            if (epoch % CFG["VAL_BEAM_EVERY"] == 0) or (epoch == CFG["MAIN_EPOCHS"]) or (epoch == CFG["TOTAL_EPOCHS"]):
                evaluate_beam_with_mass_and_fp(
                    eval_net, val_loader, val_ik14_list, val_smi_list, id2tok,
                    BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype,
                    beam_width=CFG["VAL_BEAM_WIDTH"], max_mols=CFG["VAL_BEAM_MAX_MOLS"],
                    print_samples=2, label="RSF-VAL", constrained=CFG["CONSTRAINED_BEAM"],
                )
                if np_loader_single is not None:
                    evaluate_beam_with_mass_and_fp(
                        eval_net, np_loader_single, np_ik14_list, np_smi_list, id2tok,
                        BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype,
                        beam_width=CFG["VAL_BEAM_WIDTH"], max_mols=None,
                        print_samples=1, label="RSF-NP-1SP", constrained=CFG["CONSTRAINED_BEAM"],
                    )
            print("-" * 114)

    # --------------------------------------------------------------------------
    # Stage 1 Reload & Full 4-Split Benchmark (VAL, NP-1SP, NP-MCE, NP-XPOL)
    # --------------------------------------------------------------------------
    stage1_path = CFG["RESUME_STAGE1_CKPT"] if (CFG["RESUME_STAGE1_CKPT"] and os.path.exists(CFG["RESUME_STAGE1_CKPT"])) else CFG["STAGE1_CKPT_PATH"]
    ckpt1 = torch.load(stage1_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt1["model_state_dict"])
    model.eval()
    print("\n" + "=" * 114)
    print(
        f"[STAGE 1 RELOADED] '{stage1_path}' | Best Epoch {ckpt1['epoch']} (EMA={ckpt1.get('is_ema', True)} | "
        f"ValLoss={ckpt1['val_loss']:.4f} | ValFP4096_Cos={ckpt1['val_fp_cos']:.4f} | "
        f"RingAcc={ckpt1.get('val_ring_acc', 0.0):.2f}%)"
    )
    print("=" * 114)

    if np_loader_single is not None:
        print("\n--- Stage 1 NP-1SPEC (Single-Spec Apples-to-Apples | Clean Constrained Beam-200) ---")
        evaluate_beam_with_mass_and_fp(
            model, np_loader_single, np_ik14_list, np_smi_list, id2tok,
            BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype,
            beam_width=CFG["FINAL_BEAM_WIDTH"], max_mols=None, print_samples=3, label="S1-RSF-NP1", constrained=True,
        )

    if np_loader_multice is not None:
        print("\n--- Stage 1 NP-MULTICE (<=3 Same-Adduct Packed Specs/Mol | Beam-200) ---")
        evaluate_beam_with_mass_and_fp(
            model, np_loader_multice, np_ik14_list, np_smi_list, id2tok,
            BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype,
            beam_width=CFG["FINAL_BEAM_WIDTH"], max_mols=None, print_samples=2, label="S1-RSF-MCE", constrained=True,
        )

    if np_loader_xpol is not None:
        print("\n--- Stage 1 NP-XPOL (<=3 Cross-Polarity / Cross-Adduct Packed Specs/Mol | Beam-200) ---")
        evaluate_beam_with_mass_and_fp(
            model, np_loader_xpol, np_ik14_list, np_smi_list, id2tok,
            BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype,
            beam_width=CFG["FINAL_BEAM_WIDTH"], max_mols=None, print_samples=2, label="S1-RSF-XPL", constrained=True,
        )

    print(f"\n--- Stage 1 VAL-CHECK ({CFG['STAGE1_VAL_MAX_MOLS']:,} unseen inchikey14 | Beam-200) ---")
    evaluate_beam_with_mass_and_fp(
        model, val_loader, val_ik14_list, val_smi_list, id2tok,
        BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype,
        beam_width=CFG["FINAL_BEAM_WIDTH"], max_mols=CFG["STAGE1_VAL_MAX_MOLS"],
        print_samples=3, label="S1-RSF-VAL", constrained=True,
    )

    # --------------------------------------------------------------------------
    # 9. Stage 2: Bug-Free Listwise Exact-Mass Isomer DPO (1 Pos vs K=4 Negs)
    # --------------------------------------------------------------------------
    def harvest_listwise_exact_mass_groups(ref_net):
        t_h = time.time()
        ref_net.eval()
        rng_h = np.random.RandomState(MODEL_SEED + 777)

        exp_mols  = np.where((~train_is_e180) & (train_loader.mol_counts > 0))[0]
        e180_mols = np.where((train_is_e180)  & (train_loader.mol_counts > 0))[0]
        rng_h.shuffle(exp_mols)
        rng_h.shuffle(e180_mols)
        cand_mols = np.concatenate([exp_mols, e180_mols])[: int(CFG["DPO_HARVEST_MOLS"])]

        chosen_rows = []
        for m_idx in cand_mols:
            st_r = int(train_loader.mol_offsets[m_idx])
            cnt  = int(train_loader.mol_counts[m_idx])
            chosen_rows.append(int(train_loader.flat_rows[st_r + rng_h.randint(0, cnt)]))
        chosen_rows = np.asarray(chosen_rows, dtype=np.int64)

        mb_h    = int(CFG["DPO_HARVEST_MB"])
        k_h     = int(CFG["DPO_HARVEST_BEAM"])
        k_neg   = int(CFG["DPO_K_NEG"])
        neg_tol = float(CFG["DPO_NEG_MASS_TOL_DA"])
        max_len = int(CFG["MAX_SELFIES_LEN"])
        n_bytes = (CFG["FP_DIM"] + 7) // 8

        grp_rows    = []
        grp_mols    = []
        grp_neg_tok = []
        grp_neg_fp  = []
        grp_neg_val = []
        tot_negs    = 0

        print("\n" + "#" * 114)
        print(
            f"[STAGE 2 LISTWISE HARVEST | REVERSED BPE-SELFIES] Harvesting up to K={k_neg} exact-mass wrong isomers on "
            f"{len(cand_mols):,} TRAIN mols (Exp={min(len(exp_mols), len(cand_mols)):,}) @ Clean Constrained Beam-{k_h}..."
        )
        print("#" * 114)

        with torch.no_grad():
            for st in range(0, len(cand_mols), mb_h):
                en = min(st + mb_h, len(cand_mols))
                r_b = torch.from_numpy(chosen_rows[st:en]).long()
                sp4 = train_data["spectra"][r_b].to(device, non_blocking=True)
                pr  = train_data["precursor"][r_b].to(device, non_blocking=True)
                rm  = train_data["raw_mz"][r_b].to(device, non_blocking=True)
                io  = train_data["ionization"][r_b].to(device, non_blocking=True)
                ce  = train_data["ce"][r_b].to(device, non_blocking=True)
                sp7 = expand_spec4_to_spec7(sp4, ce, io, pr)

                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    seqs, _, _, _ = ref_net.predict_beam(
                        sp7, pr, rm, io, ce,
                        beam_width=k_h, max_gen_len=CFG["MAX_GEN_LEN"], len_alpha=CFG["BEAM_LEN_ALPHA"],
                        constrained=True,
                        overshoot_tol_da=CFG["BEAM_OVERSHOOT_TOL_DA"],
                        overshoot_ppm=CFG["BEAM_OVERSHOOT_PPM"],
                        eos_tol_da=CFG["BEAM_EOS_TOL_DA"],
                        eos_tol_ppm=CFG["BEAM_EOS_TOL_PPM"],
                        eos_soft_penalty=0.0,
                    )

                seqs_cpu = seqs.cpu().tolist()
                for bi in range(en - st):
                    m_idx     = int(cand_mols[st + bi])
                    row_id    = int(chosen_rows[st + bi])
                    true_ik14 = train_ik14_list[m_idx]
                    true_mw   = float(train_exact_mws[m_idx])
                    if true_mw <= 1.0:
                        continue

                    neg_toks = np.full((k_neg, max_len), PAD_IDX, dtype=np.int16)
                    neg_toks[:, 0] = BOS_IDX
                    neg_toks[:, 1] = EOS_IDX
                    neg_fps  = np.zeros((k_neg, n_bytes), dtype=np.uint8)
                    neg_val  = np.zeros((k_neg,), dtype=np.bool_)

                    seen_neg = set()
                    n_found  = 0
                    for ki in range(k_h):
                        raw_smi = decode_rev_selfies_ids_to_smiles(
                            seqs_cpu[bi][ki], id2tok, BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX
                        )
                        if not raw_smi:
                            continue
                        parsed = parse_basic_cached(raw_smi)
                        if parsed is None:
                            continue
                        ik14, can_smi, mw = parsed
                        if ik14 == true_ik14 or ik14 in seen_neg:
                            continue
                        if abs(mw - true_mw) > neg_tol:
                            continue

                        # Canonicalize wrong isomer -> canonical SELFIES -> REVERSED BPE IDs
                        ids = Selfies_Tokenizer.encode_smiles_to_ids(can_smi)
                        if ids is None or not (1 <= len(ids) <= max_len - 2):
                            continue
                        if UNK_IDX in ids:
                            continue
                        rev_ids = ids[::-1] if CFG["REVERSE_TOKENS"] else ids

                        fp_res = get_fp4096_and_struct_cached(can_smi)
                        if fp_res is None:
                            continue
                        c_fp_bits = (fp_res[0] > 0.5).astype(np.uint8)

                        neg_toks[n_found, :] = PAD_IDX
                        neg_toks[n_found, 0] = BOS_IDX
                        neg_toks[n_found, 1 : 1 + len(rev_ids)] = np.asarray(rev_ids, dtype=np.int16)
                        neg_toks[n_found, 1 + len(rev_ids)] = EOS_IDX
                        neg_fps[n_found] = np.packbits(c_fp_bits)
                        neg_val[n_found] = True
                        seen_neg.add(ik14)
                        n_found += 1
                        if n_found >= k_neg:
                            break

                    if n_found >= 1:
                        grp_rows.append(row_id)
                        grp_mols.append(m_idx)
                        grp_neg_tok.append(neg_toks)
                        grp_neg_fp.append(neg_fps)
                        grp_neg_val.append(neg_val)
                        tot_negs += n_found

                if ((st // mb_h) + 1) % 60 == 0 or en == len(cand_mols):
                    dt = time.time() - t_h
                    print(
                        f"  [HARVEST] {en:>5,}/{len(cand_mols):,} mols | Groups={len(grp_rows):,} | "
                        f"AvgNegs/Mol={tot_negs/max(1,len(grp_rows)):.2f}/{k_neg} | {en/max(dt,1e-6):5.1f} mol/s | {dt:.1f}s"
                    )

        if len(grp_rows) == 0:
            return None

        print(f"[HARVEST DONE] Collected {len(grp_rows):,} listwise groups ({tot_negs:,} exact-mass negs) in {time.time()-t_h:.1f}s")
        return {
            "rows":    np.asarray(grp_rows, dtype=np.int64),
            "mols":    np.asarray(grp_mols, dtype=np.int64),
            "neg_tok": torch.from_numpy(np.stack(grp_neg_tok, axis=0)),
            "neg_fp":  torch.from_numpy(np.stack(grp_neg_fp,  axis=0)),
            "neg_val": torch.from_numpy(np.stack(grp_neg_val, axis=0)),
        }

    if CFG["RUN_STAGE2_DPO"]:
        ref_model = copy.deepcopy(model).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

        dpo_data = harvest_listwise_exact_mass_groups(ref_model)
        if dpo_data is not None and len(dpo_data["rows"]) >= CFG["DPO_BATCH_SIZE"]:
            N_grp  = len(dpo_data["rows"])
            dpo_bs = int(CFG["DPO_BATCH_SIZE"])
            k_neg  = int(CFG["DPO_K_NEG"])
            m_list = 1 + k_neg
            n_dpo_steps = N_grp // dpo_bs

            dpo_ema = ModelEMA(model, decay=CFG["DPO_EMA_DECAY"])
            dpo_opt = torch.optim.AdamW(
                model.parameters(), lr=CFG["DPO_LR"], weight_decay=CFG["WEIGHT_DECAY"], betas=(0.9, CFG["ADAM_BETA2"]),
            )
            dpo_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                dpo_opt, T_max=max(1, CFG["DPO_EPOCHS"] * n_dpo_steps), eta_min=2e-6,
            )
            dpo_scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

            print("\n" + "=" * 114)
            print(
                f"[STAGE 2 LISTWISE DPO START | REVERSED BPE-SELFIES] Groups={N_grp:,} (1 Pos vs K={k_neg} Negs) | "
                f"Epochs={CFG['DPO_EPOCHS']} | BS={dpo_bs} ({dpo_bs*m_list} seqs/step) | "
                f"LR={CFG['DPO_LR']:.1e} | Beta={CFG['DPO_BETA']} | MLE_W={CFG['DPO_MLE_WEIGHT']} | "
                f"FP_List_W={CFG['DPO_FP_LIST_WEIGHT']}"
            )
            print("=" * 114)

            best_dpo_score = -1.0
            best_dpo_state = None
            best_dpo_val_m = None

            for d_ep in range(1, CFG["DPO_EPOCHS"] + 1):
                model.train()
                t_d = time.time()
                perm = np.random.permutation(N_grp)
                run_dpo = run_ce = run_fpl = run_win = run_fpwin = 0.0
                n_seen = 0

                for step_i in range(1, n_dpo_steps + 1):
                    idx = perm[(step_i - 1) * dpo_bs : step_i * dpo_bs]
                    r_b = torch.from_numpy(dpo_data["rows"][idx]).long()
                    m_b = torch.from_numpy(dpo_data["mols"][idx]).long()

                    sp4  = train_data["spectra"][r_b].to(device, non_blocking=True)
                    pr   = train_data["precursor"][r_b].to(device, non_blocking=True)
                    rm   = train_data["raw_mz"][r_b].to(device, non_blocking=True)
                    io   = train_data["ionization"][r_b].to(device, non_blocking=True)
                    ce_b = train_data["ce"][r_b].to(device, non_blocking=True)
                    sp7  = expand_spec4_to_spec7(sp4, ce_b, io, pr)

                    y_pos_full = y_train_mol_tokens[m_b].long().to(device, non_blocking=True)
                    y_neg_full = dpo_data["neg_tok"][idx].long().to(device, non_blocking=True)
                    neg_valid  = dpo_data["neg_val"][idx].to(device, non_blocking=True)

                    y_all_full = torch.cat([y_pos_full.unsqueeze(1), y_neg_full], dim=1)
                    max_l = max(2, int((y_all_full != PAD_IDX).sum(dim=-1).max().item()))
                    y_all = y_all_full[:, :, :max_l].reshape(dpo_bs * m_list, max_l)

                    fp_pos_u8 = torch.from_numpy(train_fp_packed[dpo_data["mols"][idx]]).to(device, non_blocking=True)
                    fp_neg_u8 = dpo_data["neg_fp"][idx].to(device, non_blocking=True)
                    fp_pos    = unpack_fp_gpu(fp_pos_u8, CFG["FP_DIM"])
                    fp_neg    = unpack_fp_gpu(fp_neg_u8.reshape(dpo_bs * k_neg, -1), CFG["FP_DIM"]).view(dpo_bs, k_neg, CFG["FP_DIM"])
                    fp_all    = torch.cat([fp_pos.unsqueeze(1), fp_neg], dim=1)

                    ac_tgt = torch.from_numpy(train_atom_counts[dpo_data["mols"][idx]]).to(device, non_blocking=True)
                    sc_tgt = torch.from_numpy(train_struct_cls[dpo_data["mols"][idx]].astype(np.int64)).to(device, non_blocking=True)
                    cand_valid = torch.cat([torch.ones((dpo_bs, 1), dtype=torch.bool, device=device), neg_valid], dim=1)

                    dpo_opt.zero_grad(set_to_none=True)

                    with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        ref_pack_exp = _expand_enc_pack(ref_model.encode_spectra(sp7, pr, rm, io, ce_b), m_list)
                        lp_ref_all, _ = ref_model.sequence_logprob_from_memory(ref_pack_exp, y_all, len_alpha=CFG["BEAM_LEN_ALPHA"])
                        lp_ref_all = lp_ref_all.view(dpo_bs, m_list)

                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        enc_pack     = model.encode_spectra(sp7, pr, rm, io, ce_b)
                        enc_pack_exp = _expand_enc_pack(enc_pack, m_list)
                        lp_all, raw_logits_all = model.sequence_logprob_from_memory(enc_pack_exp, y_all, len_alpha=CFG["BEAM_LEN_ALPHA"])

                    with torch.amp.autocast("cuda", enabled=False):
                        lp_all = lp_all.float().view(dpo_bs, m_list)
                        rewards  = CFG["DPO_BETA"] * (lp_all - lp_ref_all.float())
                        rewards  = rewards.masked_fill(~cand_valid, -1e4)
                        dpo_loss = -F.log_softmax(rewards, dim=-1)[:, 0].mean()

                        raw_logits_pos = raw_logits_all.float().view(dpo_bs, m_list, max_l - 1, model.vocab_size)[:, 0]
                        y_pos_tgt      = y_pos_full[:, 1:max_l]
                        ce_pos         = ce_criterion(raw_logits_pos.reshape(-1, model.vocab_size), y_pos_tgt.reshape(-1))

                        fp_l     = enc_pack["fp_logits"].float()
                        fp_bce   = fp_criterion(fp_l, fp_pos.float())
                        fp_cos_l = 1.0 - F.cosine_similarity(torch.sigmoid(fp_l), fp_pos.float(), dim=-1).mean()
                        ac_loss  = atom_criterion(enc_pack["atom_preds"].float(), ac_tgt.float())
                        st_loss  = compute_struct_cls_loss(enc_pack["struct_logits"].float(), sc_tgt)

                        log_p    = -F.softplus(-fp_l).unsqueeze(1)
                        log_1mp  = -F.softplus(fp_l).unsqueeze(1)
                        bll_all  = (fp_all.float() * log_p + (1.0 - fp_all.float()) * log_1mp).mean(dim=-1) * 10.0
                        bll_sc   = (CFG["DPO_FP_TAU"] * bll_all).masked_fill(~cand_valid, -1e4)
                        fp_list  = -F.log_softmax(bll_sc, dim=-1)[:, 0].mean()

                        loss = (
                            dpo_loss
                            + CFG["DPO_MLE_WEIGHT"] * ce_pos
                            + CFG["FP_BCE_WEIGHT"] * fp_bce
                            + CFG["FP_COS_WEIGHT"] * fp_cos_l
                            + CFG["DPO_FP_LIST_WEIGHT"] * fp_list
                            + CFG["ATOM_LOSS_WEIGHT"] * ac_loss
                            + CFG["STRUCT_CLS_WEIGHT"] * st_loss
                        )

                    dpo_scaler.scale(loss).backward()
                    dpo_scaler.unscale_(dpo_opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["GRAD_CLIP"])
                    sb = dpo_scaler.get_scale()
                    dpo_scaler.step(dpo_opt)
                    dpo_scaler.update()
                    sa = dpo_scaler.get_scale()
                    if dpo_scaler.is_enabled() and sa < CFG["MIN_GRAD_SCALER_SCALE"]:
                        dpo_scaler.update(new_scale=float(CFG["MIN_GRAD_SCALER_SCALE"]))
                    if (not dpo_scaler.is_enabled()) or (sb > 0.0 and sa >= sb):
                        dpo_sched.step()
                        dpo_ema.update(model)

                    lp_neg_max  = lp_all[:, 1:].detach().masked_fill(~neg_valid, -1e9).max(dim=-1).values
                    bll_neg_max = bll_all[:, 1:].detach().masked_fill(~neg_valid, -1e9).max(dim=-1).values

                    run_dpo   += dpo_loss.item() * dpo_bs
                    run_ce    += ce_pos.item() * dpo_bs
                    run_fpl   += fp_list.item() * dpo_bs
                    run_win   += (lp_all[:, 0].detach() > lp_neg_max).float().sum().item()
                    run_fpwin += (bll_all[:, 0].detach() > bll_neg_max).float().sum().item()
                    n_seen    += dpo_bs

                    if step_i % 60 == 0 or step_i == n_dpo_steps:
                        print(
                            f"  ListDPO Ep {d_ep:02d} [{step_i:>3}/{n_dpo_steps}] | "
                            f"DPO={run_dpo/n_seen:.4f} | CE={run_ce/n_seen:.4f} | FPList={run_fpl/n_seen:.4f} | "
                            f"SeqWinAll={run_win/n_seen*100:5.1f}% | FPWinAll={run_fpwin/n_seen*100:5.1f}% | "
                            f"LR={dpo_sched.get_last_lr()[0]:.2e}"
                        )

                val_d = evaluate_tf_and_fp(dpo_ema.ema, val_loader, ce_criterion, PAD_IDX, use_amp, amp_dtype)
                print(
                    f"\n[LIST-DPO EPOCH {d_ep:02d} | {time.time()-t_d:.1f}s] ValLoss={val_d['loss']:.4f} | "
                    f"ValTokAcc={val_d['tok_acc']:.2f}% | ValFP4096_Cos={val_d['fp_cos']:.4f} | "
                    f"ValFP4096_F1={val_d['fp_f1']:.4f} | RingAcc={val_d['ring_acc']:.2f}%"
                )

                val_d_beam = evaluate_beam_with_mass_and_fp(
                    dpo_ema.ema, val_loader, val_ik14_list, val_smi_list, id2tok,
                    BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype,
                    beam_width=CFG["VAL_BEAM_WIDTH"], max_mols=CFG["VAL_BEAM_MAX_MOLS"],
                    print_samples=1, label=f"RDPO-E{d_ep}-VAL", constrained=True,
                )
                if val_d_beam["mrr25_bll"] >= best_dpo_score:
                    best_dpo_score = val_d_beam["mrr25_bll"]
                    best_dpo_state = copy.deepcopy(dpo_ema.ema.state_dict())
                    best_dpo_val_m = val_d

            if best_dpo_state is not None:
                dpo_ema.ema.load_state_dict(best_dpo_state)
            torch.save({
                "epoch": CFG["TOTAL_EPOCHS"] + CFG["DPO_EPOCHS"],
                "stage": "stage2_rev_selfies_listwise_dpo",
                "representation": "bpe_selfies_reversed",
                "is_reversed": True,
                "rev_mode": "token",
                "model_state_dict": dpo_ema.ema.state_dict(),
                "is_ema": True,
                "val_loss": best_dpo_val_m["loss"],
                "val_fp_cos": best_dpo_val_m["fp_cos"],
                "val_ring_acc": best_dpo_val_m["ring_acc"],
                "cfg": CFG,
                "vocab_size": len(Selfies_Tokenizer),
                "selfies_tokenizer_payload": tok_payload,
            }, CFG["FINAL_CKPT_PATH"])
            print(
                f"  >>> [SAVED FINAL LISTWISE-DPO CHECKPOINT] '{CFG['FINAL_CKPT_PATH']}' "
                f"(Best DPO Val-Beam100 MRR@25={best_dpo_score:.4f})"
            )

            print("\n" + "=" * 114)
            print("[FINAL STAGE-2 LISTWISE-DPO BENCHMARK (REVERSED BPE-SELFIES) — CLEAN CONSTRAINED BEAM-200]")
            print("=" * 114)
            evaluate_beam_with_mass_and_fp(
                dpo_ema.ema, val_loader, val_ik14_list, val_smi_list, id2tok,
                BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype,
                beam_width=CFG["FINAL_BEAM_WIDTH"], max_mols=CFG["FINAL_VAL_MAX_MOLS"],
                print_samples=3, label="S2-RSF-VAL", constrained=True,
            )
            if np_loader_single is not None:
                evaluate_beam_with_mass_and_fp(
                    dpo_ema.ema, np_loader_single, np_ik14_list, np_smi_list, id2tok,
                    BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype,
                    beam_width=CFG["FINAL_BEAM_WIDTH"], max_mols=None,
                    print_samples=3, label="S2-RSF-NP1", constrained=True,
                )
            if np_loader_multice is not None:
                evaluate_beam_with_mass_and_fp(
                    dpo_ema.ema, np_loader_multice, np_ik14_list, np_smi_list, id2tok,
                    BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype,
                    beam_width=CFG["FINAL_BEAM_WIDTH"], max_mols=None,
                    print_samples=2, label="S2-RSF-MCE", constrained=True,
                )
            if np_loader_xpol is not None:
                evaluate_beam_with_mass_and_fp(
                    dpo_ema.ema, np_loader_xpol, np_ik14_list, np_smi_list, id2tok,
                    BOS_IDX, PAD_IDX, EOS_IDX, UNK_IDX, use_amp, amp_dtype,
                    beam_width=CFG["FINAL_BEAM_WIDTH"], max_mols=None,
                    print_samples=2, label="S2-RSF-XPL", constrained=True,
                )
        else:
            print("[WARN] Not enough listwise groups harvested — copying Stage 1 checkpoint as final.")
            torch.save(ckpt1, CFG["FINAL_CKPT_PATH"])

    print("\n[DONE] v5.6-Turbo REVERSED BPE-SELFIES Training & Evaluation Complete.")


if __name__ == "__main__":
    main()
