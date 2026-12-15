# %% [code]
#!/usr/bin/env python3
"""
CASMI 2026 — Path 2 Milestone 9B: Official `ICEBERG 2.1` (`msg_all`, Contrastive) +
9-Scorer Dual-Ranker (`ICE + GL` + `FwdSpec-M7` + `Analog N12+` + `IsoBiEnc-v2` + `MetFrag` + `2-Way TF`)
(`10_09_02_iceberg_9scorer_m9b.py`)
=========================================================================================================
Adds MIT Coley Lab's official **ICEBERG 2.1** (`gen/best.ckpt` + contrastive `inten_contr/best.ckpt`)
as Orthogonal Channel #9 on top of our already-cached Milestone 9A 8-channel Top-32 tables!

Why `ICEBERG 2.1` + `GLACIER` (`ICE + GL`) Is So Strong (Used in Every `0.526–0.527` Public Notebook):
  • `GLACIER` predicts subformula attention DAGs (`[M+H]+` only).
  • `ICEBERG 2.1` explicitly simulates stepwise bond-cleavage DAGs (`FragGNN`) + contrastive fragment
    intensities (`IntenGNN`, `contr_weight=1.0`, `sk_tau=0.05`) with ~3x GPU speedup AND broader adduct
    support!
  • Combined with `CASMI-FwdSpec-M7` (all 12 adducts in-domain), we get a **TRIPLE forward MS/MS
    simulator ensemble (`ICEBERG 2.1 + GLACIER + CASMI-FwdSpec-M7`)** plus `Isomer-Aware Analog N12+`,
    `CASMI-IsoBiEnc-v2`, `2-Way TF`, `MetFrag-Lite`, and `M2` bio-priors — 63 strictly monotonic features!

Kaggle Setup (~10–15 min on GPU T4, Internet: OFF):
  - Utility Script : `stage1_unified_retriever` (File -> Add Utility Script)
  - Inputs (+ Add Input):
      1. `enveda-CASMI26-molecule-id-mass-spectra` (`train.parquet`)
      2. `rdkit-selfies-wheel-01` (`rdkit*.whl`)
      3. `build-glacier-offline-bundle` (`wheels/` + `gt_official/`)
      4. `build-iceberg-offline-bundle` (`ms-pred/` + `iceberg_gen.ckpt` + `iceberg_inten.ckpt`)
      5. Your completed Milestone 9A notebook (`m9a_top32_VAL.parquet`, `m9a_top32_NP-1SPEC.parquet`,
         `m9a_top32_NP-XPOL.parquet`, `reranker_hybrid_path2_m9a_8scorer.pkl`)
"""

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import re
import gc
import sys
import glob
import json
import math
import time
import shutil
import pickle
import random
import inspect
import tempfile
import warnings
import subprocess
from collections import defaultdict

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
                print(f"[INSTALL-OFFLINE] {import_name} <- {whl}")
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", whl])
                return __import__(import_name)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])
        return __import__(import_name)

rdkit = _ensure_pkg("rdkit", "rdkit", "/kaggle/input/**/rdkit*.whl")

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
    _HAS_LGB = True
except Exception:
    lgb = None
    _HAS_LGB = False

try:
    from catboost import CatBoostRanker, Pool as CatPool
    _HAS_CAT = True
except Exception:
    CatBoostRanker = None
    CatPool = None
    _HAS_CAT = False

from rdkit import Chem, RDLogger
from stage1_unified_retriever import find_file_walk, parse_adduct_params

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

CFG = {
    "OUT_DIR":             "/kaggle/working/path2_m9b_iceberg_9scorer",
    "TRAIN_PARQUET_PATH":  "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet",
    "SPLITS":              ("VAL", "NP-1SPEC", "NP-XPOL"),
    "SEED":                42,
    "CPU_WORKERS":         4,

    # ICEBERG 2.1 Simulation Settings (strictly offline!)
    "ICEBERG_MAX_Q_SPECS": 2,      # Up to 2 diverse supported-adduct spectra/mol for VAL & NP-XPOL (1 for NP-1SPEC)
    "ICEBERG_BATCH_SIZE":  64,
    "ICEBERG_MAX_NODES":   100,
    "ICEBERG_MAX_PEAKS":   60,
    "ICEBERG_CHUNK_SIZE":  15000,  # Chunk TSV every 15k triples for low peak RAM & live ETA
    "PEAK_TOL_DA":         0.015,
    "PRECURSOR_MASK_DA":   1.50,

    # 9-Scorer Fusion Settings
    "N_FOLDS":             5,
    "RRF_K_CONSENSUS":     12.0,
}


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _t0_mask_precursor(mzs, ints, raw_mz, mask_window_da=1.50):
    if len(mzs) == 0:
        return mzs, ints
    cutoff = float(raw_mz) - float(mask_window_da)
    keep = (mzs > 0.0) & (mzs < cutoff) & (ints > 0.0)
    if not np.any(keep):
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    fm = mzs[keep].astype(np.float32, copy=False)
    fi = ints[keep].astype(np.float32, copy=False)
    fi = fi / (float(fi.max()) + 1e-12)
    return fm, fi


_DGL_SHIM_FILES = {
    "__init__.py": r'''
"""Pure-PyTorch GPU drop-in shim for `dgl` (zero C++ / cp313 wheel / torchdata issues)."""
import contextlib
from collections import deque
import torch

ALL = "__ALL__"
NID = "_ID"
EID = "_ID"


class _EdgeView:
    def __init__(self, g, eids=None):
        self._g = g
        self._eids = eids

    @property
    def src(self):
        u = self._g._u if self._eids is None else self._g._u[self._eids]
        return _IndexedFrame(self._g.ndata, u)

    @property
    def dst(self):
        v = self._g._v if self._eids is None else self._g._v[self._eids]
        return _IndexedFrame(self._g.ndata, v)

    @property
    def data(self):
        if self._eids is None:
            return self._g.edata
        return _IndexedFrame(self._g.edata, self._eids)

    def edges(self):
        if self._eids is None:
            eids = torch.arange(self._g._num_edges, dtype=torch.long, device=self._g.device)
            return (self._g._u, self._g._v, eids)
        return (self._g._u[self._eids], self._g._v[self._eids], self._eids)

    def batch_size(self):
        return int(self._g._num_edges if self._eids is None else self._eids.numel())


class _IndexedFrame:
    def __init__(self, frame, idx):
        self._frame = frame
        self._idx = idx

    def __getitem__(self, key):
        return self._frame[key][self._idx]

    def get(self, key, default=None):
        return self._frame[key][self._idx] if key in self._frame else default

    def keys(self):
        return self._frame.keys()

    def items(self):
        return [(k, v[self._idx]) for k, v in self._frame.items()]

    def __contains__(self, key):
        return key in self._frame


class _NodeBatch:
    def __init__(self, g, mailbox, nids=None):
        self._g = g
        self.mailbox = mailbox
        self._nids = nids

    @property
    def data(self):
        if self._nids is None:
            return self._g.ndata
        return _IndexedFrame(self._g.ndata, self._nids)

    def nodes(self):
        if self._nids is None:
            return torch.arange(self._g._num_nodes, dtype=torch.long, device=self._g.device)
        return self._nids

    def batch_size(self):
        return int(self._g._num_nodes if self._nids is None else self._nids.numel())


class DGLGraph:
    is_block = False

    def __init__(self, u=None, v=None, num_nodes=None, batch_num_nodes=None, batch_num_edges=None):
        if u is None and v is None:
            u, v = [], []
        elif v is None and hasattr(u, "tocoo"):
            coo = u.tocoo()
            u, v = coo.row, coo.col
            if num_nodes is None:
                num_nodes = int(max(coo.shape))
        self._u = torch.as_tensor(u, dtype=torch.long).reshape(-1)
        self._v = torch.as_tensor(v, dtype=torch.long).reshape(-1)
        if num_nodes is None:
            if self._u.numel() > 0:
                num_nodes = int(max(int(self._u.max().item()), int(self._v.max().item())) + 1)
            else:
                num_nodes = 0
        self._num_nodes = int(num_nodes)
        self._num_edges = int(self._u.numel())
        self.ndata = {}
        self.edata = {}
        dev = self._u.device
        self._batch_num_nodes = (
            torch.as_tensor(batch_num_nodes, dtype=torch.long, device=dev)
            if batch_num_nodes is not None
            else torch.tensor([self._num_nodes], dtype=torch.long, device=dev)
        )
        self._batch_num_edges = (
            torch.as_tensor(batch_num_edges, dtype=torch.long, device=dev)
            if batch_num_edges is not None
            else torch.tensor([self._num_edges], dtype=torch.long, device=dev)
        )

    @property
    def srcdata(self):
        return self.ndata

    @property
    def dstdata(self):
        return self.ndata

    @property
    def device(self):
        return self._u.device

    @property
    def idtype(self):
        return self._u.dtype

    @property
    def batch_size(self):
        return int(self._batch_num_nodes.numel())

    @property
    def ntypes(self):
        return ["_N"]

    @property
    def etypes(self):
        return ["_E"]

    @property
    def canonical_etypes(self):
        return [("_N", "_E", "_N")]

    @property
    def is_homogeneous(self):
        return True

    def num_nodes(self, ntype=None):
        return self._num_nodes

    def number_of_nodes(self, ntype=None):
        return self._num_nodes

    def num_src_nodes(self, ntype=None):
        return self._num_nodes

    def num_dst_nodes(self, ntype=None):
        return self._num_nodes

    def num_edges(self, etype=None):
        return self._num_edges

    def number_of_edges(self, etype=None):
        return self._num_edges

    def nodes(self, ntype=None):
        return torch.arange(self._num_nodes, dtype=torch.long, device=self.device)

    def edges(self, form="uv", order=None, etype=None):
        if form == "uv":
            return (self._u, self._v)
        if form == "eid":
            return torch.arange(self._num_edges, dtype=torch.long, device=self.device)
        if form == "all":
            return (self._u, self._v, torch.arange(self._num_edges, dtype=torch.long, device=self.device))
        raise ValueError(f"Unsupported form={form}")

    def batch_num_nodes(self, ntype=None):
        return self._batch_num_nodes

    def batch_num_edges(self, etype=None):
        return self._batch_num_edges

    def set_batch_num_nodes(self, val):
        self._batch_num_nodes = torch.as_tensor(val, dtype=torch.long, device=self.device)

    def set_batch_num_edges(self, val):
        self._batch_num_edges = torch.as_tensor(val, dtype=torch.long, device=self.device)

    def in_degrees(self, v=ALL, etype=None):
        deg = torch.bincount(self._v, minlength=self._num_nodes) if self._num_nodes > 0 else torch.empty(0, dtype=torch.long, device=self.device)
        if v is ALL or v is None:
            return deg
        return deg[v]

    def out_degrees(self, u=ALL, etype=None):
        deg = torch.bincount(self._u, minlength=self._num_nodes) if self._num_nodes > 0 else torch.empty(0, dtype=torch.long, device=self.device)
        if u is ALL or u is None:
            return deg
        return deg[u]

    @contextlib.contextmanager
    def local_scope(self):
        old_n = dict(self.ndata)
        old_e = dict(self.edata)
        try:
            yield self
        finally:
            self.ndata.clear()
            self.ndata.update(old_n)
            self.edata.clear()
            self.edata.update(old_e)

    def to(self, device, **kwargs):
        g2 = DGLGraph(
            self._u.to(device),
            self._v.to(device),
            num_nodes=self._num_nodes,
            batch_num_nodes=self._batch_num_nodes.to(device),
            batch_num_edges=self._batch_num_edges.to(device),
        )
        g2.ndata = {k: (val.to(device) if torch.is_tensor(val) else val) for k, val in self.ndata.items()}
        g2.edata = {k: (val.to(device) if torch.is_tensor(val) else val) for k, val in self.edata.items()}
        return g2

    def cpu(self):
        return self.to(torch.device("cpu"))

    def cuda(self, device=None):
        return self.to(torch.device("cuda" if device is None else device))

    def clone(self):
        g2 = DGLGraph(
            self._u.clone(),
            self._v.clone(),
            num_nodes=self._num_nodes,
            batch_num_nodes=self._batch_num_nodes.clone(),
            batch_num_edges=self._batch_num_edges.clone(),
        )
        g2.ndata = {k: (val.clone() if torch.is_tensor(val) else val) for k, val in self.ndata.items()}
        g2.edata = {k: (val.clone() if torch.is_tensor(val) else val) for k, val in self.edata.items()}
        return g2

    def int(self):
        return self

    def long(self):
        return self

    def add_nodes(self, num, data=None, ntype=None):
        self._num_nodes += int(num)
        if self._batch_num_nodes.numel() == 1:
            self._batch_num_nodes = torch.tensor([self._num_nodes], dtype=torch.long, device=self.device)
        if isinstance(data, dict):
            for k, v in data.items():
                vt = torch.as_tensor(v, device=self.device)
                self.ndata[k] = torch.cat([self.ndata[k], vt], dim=0) if k in self.ndata else vt

    def add_edges(self, u, v, data=None, etype=None):
        ut = torch.as_tensor(u, dtype=torch.long, device=self.device).reshape(-1)
        vt = torch.as_tensor(v, dtype=torch.long, device=self.device).reshape(-1)
        self._u = torch.cat([self._u, ut], dim=0)
        self._v = torch.cat([self._v, vt], dim=0)
        self._num_edges = int(self._u.numel())
        if self._batch_num_edges.numel() == 1:
            self._batch_num_edges = torch.tensor([self._num_edges], dtype=torch.long, device=self.device)
        if isinstance(data, dict):
            for k, val in data.items():
                val_t = torch.as_tensor(val, device=self.device)
                self.edata[k] = torch.cat([self.edata[k], val_t], dim=0) if k in self.edata else val_t

    def add_self_loop(self):
        return add_self_loop(self)

    def remove_self_loop(self):
        return remove_self_loop(self)

    def _resolve_eids(self, edges):
        if edges is ALL or edges is None or (isinstance(edges, str) and edges == ALL):
            return None
        dev = self.device
        if isinstance(edges, tuple) and len(edges) == 2:
            qu = torch.as_tensor(edges[0], dtype=torch.long, device=dev).reshape(-1)
            qv = torch.as_tensor(edges[1], dtype=torch.long, device=dev).reshape(-1)
            key_g = self._u * max(self._num_nodes, 1) + self._v
            key_q = qu * max(self._num_nodes, 1) + qv
            eq = key_g.unsqueeze(0) == key_q.unsqueeze(1)
            return eq.float().argmax(dim=1).long()
        if torch.is_tensor(edges):
            et = edges.to(dev)
            if et.dtype == torch.bool:
                return torch.nonzero(et.reshape(-1), as_tuple=False).reshape(-1).long()
            return et.reshape(-1).long()
        if hasattr(edges, "dtype") and str(edges.dtype) == "bool":
            return torch.nonzero(torch.as_tensor(edges, dtype=torch.bool, device=dev).reshape(-1), as_tuple=False).reshape(-1).long()
        return torch.as_tensor(edges, dtype=torch.long, device=dev).reshape(-1)

    def _resolve_nids(self, v):
        if v is ALL or v is None or (isinstance(v, str) and v == ALL):
            return None
        dev = self.device
        if torch.is_tensor(v):
            vt = v.to(dev)
            if vt.dtype == torch.bool:
                return torch.nonzero(vt.reshape(-1), as_tuple=False).reshape(-1).long()
            return vt.reshape(-1).long()
        if hasattr(v, "dtype") and str(v.dtype) == "bool":
            return torch.nonzero(torch.as_tensor(v, dtype=torch.bool, device=dev).reshape(-1), as_tuple=False).reshape(-1).long()
        return torch.as_tensor(v, dtype=torch.long, device=dev).reshape(-1)

    def apply_edges(self, func, edges=ALL, etype=None):
        eids = self._resolve_eids(edges)
        if callable(func) and not getattr(func, "_is_dgl_builtin", False):
            out = func(_EdgeView(self, eids=eids))
        else:
            out = _run_builtin_msg(self, func, eids=eids)
        if not isinstance(out, dict):
            return
        if eids is None:
            self.edata.update(out)
        else:
            for k, val in out.items():
                if not torch.is_tensor(val):
                    continue
                if (
                    k in self.edata
                    and torch.is_tensor(self.edata[k])
                    and self.edata[k].shape[0] == self._num_edges
                    and tuple(self.edata[k].shape[1:]) == tuple(val.shape[1:])
                    and self.edata[k].dtype == val.dtype
                ):
                    buf = self.edata[k].clone()
                else:
                    buf = torch.zeros((self._num_edges,) + tuple(val.shape[1:]), dtype=val.dtype, device=val.device)
                if eids.numel() > 0:
                    buf[eids] = val
                self.edata[k] = buf

    def apply_nodes(self, func, v=ALL, ntype=None):
        nids = self._resolve_nids(v)
        out = func(_NodeBatch(self, {}, nids=nids))
        if not isinstance(out, dict):
            return
        if nids is None:
            self.ndata.update(out)
        else:
            for k, val in out.items():
                if not torch.is_tensor(val):
                    continue
                if (
                    k in self.ndata
                    and torch.is_tensor(self.ndata[k])
                    and self.ndata[k].shape[0] == self._num_nodes
                    and tuple(self.ndata[k].shape[1:]) == tuple(val.shape[1:])
                    and self.ndata[k].dtype == val.dtype
                ):
                    buf = self.ndata[k].clone()
                else:
                    buf = torch.zeros((self._num_nodes,) + tuple(val.shape[1:]), dtype=val.dtype, device=val.device)
                if nids.numel() > 0:
                    buf[nids] = val
                self.ndata[k] = buf

    def send_and_recv(self, edges, message_func, reduce_func, apply_node_func=None, etype=None):
        eids = self._resolve_eids(edges)
        if eids is None:
            return self.update_all(message_func, reduce_func, apply_node_func=apply_node_func, etype=etype)
        if getattr(message_func, "_is_dgl_builtin", False):
            msgs = _run_builtin_msg(self, message_func, eids=eids)
        else:
            msgs = message_func(_EdgeView(self, eids=eids))
        if not getattr(reduce_func, "_is_dgl_builtin", False):
            raise NotImplementedError("Custom Python reduce_func is not supported in pure-PyTorch DGL shim")
        dst = self._v[eids]
        msg = msgs[reduce_func.msg]
        red_all = _scatter_to_nodes(msg, dst, self._num_nodes, reduce_func.op)
        recv_nodes = torch.unique(dst) if dst.numel() > 0 else torch.empty(0, dtype=torch.long, device=self.device)
        k = reduce_func.out
        if (
            k in self.ndata
            and torch.is_tensor(self.ndata[k])
            and self.ndata[k].shape == red_all.shape
            and self.ndata[k].dtype == red_all.dtype
        ):
            buf = self.ndata[k].clone()
            if recv_nodes.numel() > 0:
                buf[recv_nodes] = red_all[recv_nodes]
            self.ndata[k] = buf
        else:
            self.ndata[k] = red_all
        if apply_node_func is not None and recv_nodes.numel() > 0:
            self.apply_nodes(apply_node_func, v=recv_nodes)

    def update_all(self, message_func, reduce_func, apply_node_func=None, etype=None):
        if getattr(message_func, "_is_dgl_builtin", False):
            msgs = _run_builtin_msg(self, message_func)
        else:
            msgs = message_func(_EdgeView(self))
        if getattr(reduce_func, "_is_dgl_builtin", False):
            res = _run_builtin_reduce(self, msgs, reduce_func)
            self.ndata.update(res)
        else:
            raise NotImplementedError("Custom Python reduce_func is not supported in pure-PyTorch DGL shim")
        if apply_node_func is not None:
            out = apply_node_func(_NodeBatch(self, msgs))
            if isinstance(out, dict):
                self.ndata.update(out)

    def adj(self, etype=None, transpose=False, scipy_fmt=None):
        u, v = (self._v, self._u) if transpose else (self._u, self._v)
        idx = torch.stack([u, v], dim=0)
        vals = torch.ones(self._num_edges, dtype=torch.float32, device=self.device)
        return torch.sparse_coo_tensor(idx, vals, (self._num_nodes, self._num_nodes))

    adjacency_matrix = adj

    def subgraph(self, nodes, relabel_nodes=True, store_ids=True, output_device=None):
        N = self._num_nodes
        dev = self.device
        if torch.is_tensor(nodes):
            nids = (
                torch.nonzero(nodes.to(dev), as_tuple=False).reshape(-1).long()
                if nodes.dtype == torch.bool
                else nodes.to(dev, dtype=torch.long).reshape(-1)
            )
        elif hasattr(nodes, "dtype") and str(nodes.dtype) == "bool":
            nids = torch.nonzero(torch.as_tensor(nodes, dtype=torch.bool, device=dev), as_tuple=False).reshape(-1).long()
        else:
            nids = torch.as_tensor(nodes, dtype=torch.long, device=dev).reshape(-1)

        if relabel_nodes:
            mapping = torch.full((N,), -1, dtype=torch.long, device=dev)
            if nids.numel() > 0:
                mapping[nids] = torch.arange(nids.numel(), dtype=torch.long, device=dev)
            if self._num_edges > 0 and N > 0:
                nu = mapping[self._u]
                nv = mapping[self._v]
                keep_e = (nu >= 0) & (nv >= 0)
                eids = torch.nonzero(keep_e, as_tuple=False).reshape(-1).long()
                sub_u, sub_v = nu[keep_e], nv[keep_e]
            else:
                eids = torch.empty(0, dtype=torch.long, device=dev)
                sub_u = torch.empty(0, dtype=torch.long, device=dev)
                sub_v = torch.empty(0, dtype=torch.long, device=dev)
            sub_n = int(nids.numel())
        else:
            keep_n = torch.zeros((N,), dtype=torch.bool, device=dev)
            if nids.numel() > 0:
                keep_n[nids] = True
            if self._num_edges > 0 and N > 0:
                keep_e = keep_n[self._u] & keep_n[self._v]
                eids = torch.nonzero(keep_e, as_tuple=False).reshape(-1).long()
                sub_u, sub_v = self._u[keep_e], self._v[keep_e]
            else:
                eids = torch.empty(0, dtype=torch.long, device=dev)
                sub_u = torch.empty(0, dtype=torch.long, device=dev)
                sub_v = torch.empty(0, dtype=torch.long, device=dev)
            sub_n = N

        sg = DGLGraph(sub_u, sub_v, num_nodes=sub_n)
        for k, val in self.ndata.items():
            if torch.is_tensor(val):
                sg.ndata[k] = val[nids] if relabel_nodes else val
        for k, val in self.edata.items():
            if torch.is_tensor(val):
                sg.edata[k] = val[eids]
        if store_ids:
            sg.ndata[NID] = nids if relabel_nodes else torch.arange(N, dtype=torch.long, device=dev)
            sg.edata[EID] = eids
        if output_device is not None:
            sg = sg.to(output_device)
        return sg

    def edge_subgraph(self, edges, relabel_nodes=True, store_ids=True, output_device=None):
        dev = self.device
        if torch.is_tensor(edges) and edges.dtype == torch.bool:
            eids = torch.nonzero(edges.to(dev), as_tuple=False).reshape(-1).long()
        else:
            eids = torch.as_tensor(edges, dtype=torch.long, device=dev).reshape(-1)
        su, sv = self._u[eids], self._v[eids]
        if relabel_nodes:
            nids = torch.unique(torch.cat([su, sv], dim=0)) if eids.numel() > 0 else torch.empty(0, dtype=torch.long, device=dev)
            mapping = torch.full((self._num_nodes,), -1, dtype=torch.long, device=dev)
            if nids.numel() > 0:
                mapping[nids] = torch.arange(nids.numel(), dtype=torch.long, device=dev)
            sg = DGLGraph(mapping[su], mapping[sv], num_nodes=int(nids.numel()))
            for k, val in self.ndata.items():
                if torch.is_tensor(val):
                    sg.ndata[k] = val[nids]
        else:
            nids = torch.arange(self._num_nodes, dtype=torch.long, device=dev)
            sg = DGLGraph(su, sv, num_nodes=self._num_nodes)
            for k, val in self.ndata.items():
                if torch.is_tensor(val):
                    sg.ndata[k] = val
        for k, val in self.edata.items():
            if torch.is_tensor(val):
                sg.edata[k] = val[eids]
        if store_ids:
            sg.ndata[NID] = nids
            sg.edata[EID] = eids
        if output_device is not None:
            sg = sg.to(output_device)
        return sg

    def remove_nodes(self, nids, store_ids=False):
        dev = self.device
        keep = torch.ones((self._num_nodes,), dtype=torch.bool, device=dev)
        rm = torch.as_tensor(nids, dtype=torch.long, device=dev).reshape(-1)
        if rm.numel() > 0:
            keep[rm] = False
        return self.subgraph(keep, relabel_nodes=True, store_ids=store_ids)

    def remove_edges(self, eids, store_ids=False):
        dev = self.device
        keep = torch.ones((self._num_edges,), dtype=torch.bool, device=dev)
        rm = torch.as_tensor(eids, dtype=torch.long, device=dev).reshape(-1)
        if rm.numel() > 0:
            keep[rm] = False
        return self.edge_subgraph(keep, relabel_nodes=False, store_ids=store_ids)

    def find_edges(self, eids, etype=None):
        et = torch.as_tensor(eids, dtype=torch.long, device=self.device).reshape(-1)
        return (self._u[et], self._v[et])

    def reorder_graph(self, node_permute_algo=None, edge_permute_algo="src", store_ids=True, permute_config=None, nodes_perm=None):
        return reorder_graph(self, node_permute_algo=node_permute_algo, edge_permute_algo=edge_permute_algo,
                             store_ids=store_ids, permute_config=permute_config, nodes_perm=nodes_perm)

    def reverse(self, copy_ndata=True, copy_edata=False):
        g2 = DGLGraph(self._v.clone(), self._u.clone(), num_nodes=self._num_nodes,
                      batch_num_nodes=self._batch_num_nodes.clone(), batch_num_edges=self._batch_num_edges.clone())
        if copy_ndata:
            g2.ndata = dict(self.ndata)
        if copy_edata:
            g2.edata = dict(self.edata)
        return g2

    def in_edges(self, v=ALL, form="uv", etype=None):
        if v is ALL:
            eids = torch.arange(self._num_edges, dtype=torch.long, device=self.device)
        else:
            vt = torch.as_tensor(v, dtype=torch.long, device=self.device).reshape(-1)
            mask = torch.isin(self._v, vt)
            eids = torch.nonzero(mask, as_tuple=False).reshape(-1).long()
        if form == "uv": return (self._u[eids], self._v[eids])
        if form == "eid": return eids
        return (self._u[eids], self._v[eids], eids)

    def out_edges(self, u=ALL, form="uv", etype=None):
        if u is ALL:
            eids = torch.arange(self._num_edges, dtype=torch.long, device=self.device)
        else:
            ut = torch.as_tensor(u, dtype=torch.long, device=self.device).reshape(-1)
            mask = torch.isin(self._u, ut)
            eids = torch.nonzero(mask, as_tuple=False).reshape(-1).long()
        if form == "uv": return (self._u[eids], self._v[eids])
        if form == "eid": return eids
        return (self._u[eids], self._v[eids], eids)


def _dgl_bcast_pair(a: torch.Tensor, b: torch.Tensor):
    """DGL binary message broadcasting aligns on dim 0 (edge dim) and pads trailing dims with 1s."""
    while a.dim() < b.dim():
        a = a.unsqueeze(-1)
    while b.dim() < a.dim():
        b = b.unsqueeze(-1)
    return a, b


def _run_builtin_msg(g: DGLGraph, fn_desc, eids=None):
    op = fn_desc.op
    u = g._u if eids is None else g._u[eids]
    v = g._v if eids is None else g._v[eids]
    def _ed(k):
        return g.edata[k] if eids is None else g.edata[k][eids]
    if op == "copy_u":
        return {fn_desc.out: g.ndata[fn_desc.lhs][u]}
    if op == "copy_e":
        return {fn_desc.out: _ed(fn_desc.lhs)}
    if op == "u_add_e":
        a, b = _dgl_bcast_pair(g.ndata[fn_desc.lhs][u], _ed(fn_desc.rhs))
        return {fn_desc.out: a + b}
    if op == "u_mul_e":
        a, b = _dgl_bcast_pair(g.ndata[fn_desc.lhs][u], _ed(fn_desc.rhs))
        return {fn_desc.out: a * b}
    if op == "u_sub_e":
        a, b = _dgl_bcast_pair(g.ndata[fn_desc.lhs][u], _ed(fn_desc.rhs))
        return {fn_desc.out: a - b}
    if op == "u_div_e":
        a, b = _dgl_bcast_pair(g.ndata[fn_desc.lhs][u], _ed(fn_desc.rhs))
        return {fn_desc.out: a / b}
    if op == "u_add_v":
        a, b = _dgl_bcast_pair(g.ndata[fn_desc.lhs][u], g.ndata[fn_desc.rhs][v])
        return {fn_desc.out: a + b}
    if op == "u_mul_v":
        a, b = _dgl_bcast_pair(g.ndata[fn_desc.lhs][u], g.ndata[fn_desc.rhs][v])
        return {fn_desc.out: a * b}
    if op == "u_sub_v":
        a, b = _dgl_bcast_pair(g.ndata[fn_desc.lhs][u], g.ndata[fn_desc.rhs][v])
        return {fn_desc.out: a - b}
    if op == "u_dot_v":
        a, b = _dgl_bcast_pair(g.ndata[fn_desc.lhs][u], g.ndata[fn_desc.rhs][v])
        return {fn_desc.out: (a * b).sum(dim=-1, keepdim=True)}
    if op == "u_dot_e":
        a, b = _dgl_bcast_pair(g.ndata[fn_desc.lhs][u], _ed(fn_desc.rhs))
        return {fn_desc.out: (a * b).sum(dim=-1, keepdim=True)}
    if op in ("e_mul_v", "v_mul_e"):
        e_t = _ed(fn_desc.lhs) if op == "e_mul_v" else _ed(fn_desc.rhs)
        v_t = g.ndata[fn_desc.rhs][v] if op == "e_mul_v" else g.ndata[fn_desc.lhs][v]
        a, b = _dgl_bcast_pair(e_t, v_t)
        return {fn_desc.out: a * b}
    if op in ("e_add_v", "v_add_e"):
        e_t = _ed(fn_desc.lhs) if op == "e_add_v" else _ed(fn_desc.rhs)
        v_t = g.ndata[fn_desc.rhs][v] if op == "e_add_v" else g.ndata[fn_desc.lhs][v]
        a, b = _dgl_bcast_pair(e_t, v_t)
        return {fn_desc.out: a + b}
    if op in ("e_dot_v", "v_dot_e"):
        e_t = _ed(fn_desc.lhs) if op == "e_dot_v" else _ed(fn_desc.rhs)
        v_t = g.ndata[fn_desc.rhs][v] if op == "e_dot_v" else g.ndata[fn_desc.lhs][v]
        a, b = _dgl_bcast_pair(e_t, v_t)
        return {fn_desc.out: (a * b).sum(dim=-1, keepdim=True)}
    raise NotImplementedError(f"Unsupported DGL message op: {op}")


def _scatter_to_nodes(msg: torch.Tensor, dst: torch.Tensor, num_nodes: int, op: str):
    out_shape = (num_nodes,) + tuple(msg.shape[1:])
    if msg.shape[0] == 0:
        return torch.zeros(out_shape, dtype=msg.dtype, device=msg.device)
    idx = dst.view(-1, *([1] * (msg.dim() - 1))).expand_as(msg)
    if op == "sum":
        out = torch.zeros(out_shape, dtype=msg.dtype, device=msg.device)
        return out.scatter_add_(0, idx, msg)
    if op == "mean":
        out = torch.zeros(out_shape, dtype=msg.dtype, device=msg.device)
        out.scatter_add_(0, idx, msg)
        cnt = torch.bincount(dst, minlength=num_nodes).to(dtype=msg.dtype, device=msg.device).clamp(min=1.0)
        return out / cnt.view(-1, *([1] * (msg.dim() - 1)))
    if op in ("max", "min"):
        mode = "amax" if op == "max" else "amin"
        if msg.is_floating_point():
            init = float("-inf") if op == "max" else float("inf")
        elif msg.dtype == torch.bool:
            init = False if op == "max" else True
        else:
            init = torch.iinfo(msg.dtype).min if op == "max" else torch.iinfo(msg.dtype).max
        out = torch.full(out_shape, init, dtype=msg.dtype, device=msg.device)
        out.scatter_reduce_(0, idx, msg, reduce=mode, include_self=False)
        cnt = torch.bincount(dst, minlength=num_nodes).to(device=msg.device)
        mask = (cnt > 0).view(-1, *([1] * (msg.dim() - 1)))
        return torch.where(mask, out, torch.zeros_like(out))
    raise NotImplementedError(f"Unsupported DGL reduce op: {op}")


def _run_builtin_reduce(g: DGLGraph, msgs, fn_desc):
    msg = msgs[fn_desc.msg]
    return {fn_desc.out: _scatter_to_nodes(msg, g._v, g._num_nodes, fn_desc.op)}


def graph(data, num_nodes=None, idtype=None, device=None):
    if isinstance(data, tuple) and len(data) == 2:
        u, v = data
    elif hasattr(data, "tocoo"):
        coo = data.tocoo()
        u, v = coo.row, coo.col
        if num_nodes is None:
            num_nodes = int(max(coo.shape))
    else:
        raise ValueError(f"Unsupported dgl.graph input type: {type(data)}")
    g = DGLGraph(u, v, num_nodes=num_nodes)
    if device is not None:
        g = g.to(device)
    return g


def heterograph(data_dict, num_nodes_dict=None, idtype=None, device=None):
    first_k = next(iter(data_dict))
    nn_val = None
    if isinstance(num_nodes_dict, dict) and num_nodes_dict:
        nn_val = next(iter(num_nodes_dict.values()))
    return graph(data_dict[first_k], num_nodes=nn_val, idtype=idtype, device=device)


def batch(graphs, ndata=ALL, edata=ALL):
    if not graphs:
        return DGLGraph([], [], num_nodes=0)
    dev = graphs[0].device
    us, vs = [], []
    bnn, bne = [], []
    offset = 0
    for g in graphs:
        us.append(g._u.to(dev) + offset)
        vs.append(g._v.to(dev) + offset)
        bnn.append(g._batch_num_nodes.to(dev))
        bne.append(g._batch_num_edges.to(dev))
        offset += g._num_nodes
    u_cat = torch.cat(us, dim=0) if us else torch.empty(0, dtype=torch.long, device=dev)
    v_cat = torch.cat(vs, dim=0) if vs else torch.empty(0, dtype=torch.long, device=dev)
    bg = DGLGraph(
        u_cat,
        v_cat,
        num_nodes=offset,
        batch_num_nodes=torch.cat(bnn, dim=0),
        batch_num_edges=torch.cat(bne, dim=0),
    )
    n_keys = set.intersection(*(set(g.ndata.keys()) for g in graphs)) if ndata is ALL else list(ndata)
    for k in n_keys:
        if all(torch.is_tensor(g.ndata[k]) for g in graphs):
            bg.ndata[k] = torch.cat([g.ndata[k].to(dev) for g in graphs], dim=0)
    e_keys = set.intersection(*(set(g.edata.keys()) for g in graphs)) if edata is ALL else list(edata)
    for k in e_keys:
        if all(torch.is_tensor(g.edata[k]) for g in graphs):
            bg.edata[k] = torch.cat([g.edata[k].to(dev) for g in graphs], dim=0)
    return bg


def unbatch(g, node_split=None, edge_split=None):
    bnn = (node_split if node_split is not None else g._batch_num_nodes).tolist()
    bne = (edge_split if edge_split is not None else g._batch_num_edges).tolist()
    out = []
    n_off, e_off = 0, 0
    for nn_i, ne_i in zip(bnn, bne):
        u_i = g._u[e_off : e_off + ne_i] - n_off
        v_i = g._v[e_off : e_off + ne_i] - n_off
        gi = DGLGraph(u_i, v_i, num_nodes=nn_i)
        for k, val in g.ndata.items():
            if torch.is_tensor(val):
                gi.ndata[k] = val[n_off : n_off + nn_i]
        for k, val in g.edata.items():
            if torch.is_tensor(val):
                gi.edata[k] = val[e_off : e_off + ne_i]
        out.append(gi)
        n_off += nn_i
        e_off += ne_i
    return out


def add_self_loop(g):
    nodes = torch.arange(g._num_nodes, dtype=torch.long, device=g.device)
    g2 = DGLGraph(
        torch.cat([g._u, nodes], dim=0),
        torch.cat([g._v, nodes], dim=0),
        num_nodes=g._num_nodes,
        batch_num_nodes=g._batch_num_nodes.clone(),
        batch_num_edges=g._batch_num_edges + g._batch_num_nodes,
    )
    g2.ndata = dict(g.ndata)
    return g2


def remove_self_loop(g):
    keep = g._u != g._v
    g2 = DGLGraph(g._u[keep], g._v[keep], num_nodes=g._num_nodes)
    g2.ndata = dict(g.ndata)
    g2.edata = {k: (v[keep] if torch.is_tensor(v) else v) for k, v in g.edata.items()}
    return g2


def to_bidirected(g, copy_ndata=False):
    u = torch.cat([g._u, g._v], dim=0)
    v = torch.cat([g._v, g._u], dim=0)
    g2 = DGLGraph(u, v, num_nodes=g._num_nodes)
    if copy_ndata:
        g2.ndata = dict(g.ndata)
    return g2


def node_subgraph(g, nodes, relabel_nodes=True, store_ids=True, output_device=None):
    return g.subgraph(nodes, relabel_nodes=relabel_nodes, store_ids=store_ids, output_device=output_device)


def edge_subgraph(g, edges, relabel_nodes=True, store_ids=True, output_device=None):
    return g.edge_subgraph(edges, relabel_nodes=relabel_nodes, store_ids=store_ids, output_device=output_device)


def reverse(g, copy_ndata=True, copy_edata=False):
    return g.reverse(copy_ndata=copy_ndata, copy_edata=copy_edata)


def remove_nodes(g, nids, store_ids=False):
    return g.remove_nodes(nids, store_ids=store_ids)


def remove_edges(g, eids, store_ids=False):
    return g.remove_edges(eids, store_ids=store_ids)


def reorder_graph(g: DGLGraph, node_permute_algo=None, edge_permute_algo="src", store_ids=True, permute_config=None, nodes_perm=None):
    """Exact DGL `reorder_graph`: supports auto-probed `DGL_SHIM_PERM_INV` ('0': new_i<-perm[new_i], '1': new_i=perm[old_i])."""
    import os as _os
    dev = g.device
    N = g._num_nodes
    perm = nodes_perm
    if perm is None and isinstance(permute_config, dict):
        perm = permute_config.get("nodes_perm")
    if perm is not None:
        p_t = torch.as_tensor(perm, dtype=torch.long, device=dev).reshape(-1)
        if _os.environ.get("DGL_SHIM_PERM_INV", "0") == "1" and p_t.numel() == N:
            # `p_t[old_id] = new_id` -> invert so `nids[new_id] = old_id`!
            nids = torch.empty_like(p_t)
            nids[p_t] = torch.arange(N, dtype=torch.long, device=dev)
        else:
            nids = p_t
    else:
        nids = torch.arange(N, dtype=torch.long, device=dev)

    mapping = torch.full((N,), -1, dtype=torch.long, device=dev)
    if nids.numel() > 0:
        mapping[nids] = torch.arange(nids.numel(), dtype=torch.long, device=dev)
    if g._num_edges > 0 and N > 0:
        new_u = mapping[g._u]
        new_v = mapping[g._v]
        if edge_permute_algo == "src":
            e_ord = torch.argsort(new_u, stable=True)
        elif edge_permute_algo == "dst":
            e_ord = torch.argsort(new_v, stable=True)
        else:
            e_ord = torch.arange(g._num_edges, dtype=torch.long, device=dev)
        new_u, new_v = new_u[e_ord], new_v[e_ord]
    else:
        e_ord = torch.empty(0, dtype=torch.long, device=dev)
        new_u = torch.empty(0, dtype=torch.long, device=dev)
        new_v = torch.empty(0, dtype=torch.long, device=dev)

    rg = DGLGraph(new_u, new_v, num_nodes=int(nids.numel()))
    for k, val in g.ndata.items():
        if torch.is_tensor(val):
            rg.ndata[k] = val[nids]
    for k, val in g.edata.items():
        if torch.is_tensor(val):
            rg.edata[k] = val[e_ord]
    if store_ids:
        rg.ndata[NID] = nids
        rg.edata[EID] = e_ord
    return rg


def random_walk_pe(g: DGLGraph, k: int, eweight_name=None):
    """Exact DGL `random_walk_pe(g, k)`: returns `[N, k]` diagonal of random-walk transition matrix powers P^1..P^k."""
    N = g._num_nodes
    dev = g.device
    if N == 0:
        return torch.zeros((0, int(k)), dtype=torch.float32, device=dev)
    A = torch.zeros((N, N), dtype=torch.float32, device=dev)
    if g._num_edges > 0:
        w = g.edata[eweight_name].float() if (eweight_name and eweight_name in g.edata) else torch.ones(g._num_edges, dtype=torch.float32, device=dev)
        A.index_put_((g._u, g._v), w, accumulate=True)
    deg = A.sum(dim=1, keepdim=True)
    P = torch.where(deg > 0, A / deg.clamp(min=1e-12), torch.zeros_like(A))
    cur = P
    cols = []
    for _ in range(int(k)):
        cols.append(torch.diagonal(cur))
        cur = cur @ P
    return torch.stack(cols, dim=-1)


def from_networkx(nx_graph, node_attrs=None, edge_attrs=None):
    nodes = list(nx_graph.nodes())
    nmap = {n: i for i, n in enumerate(nodes)}
    us, vs = [], []
    for u, v in nx_graph.edges():
        us.append(nmap[u])
        vs.append(nmap[v])
    return DGLGraph(us, vs, num_nodes=len(nodes))


def shortest_dist(g: DGLGraph, root=None, return_paths=False):
    """Exact BFS all-pairs (or single-source) shortest distances & shortest-path edge IDs."""
    N = g._num_nodes
    dev = g.device
    u_list = g._u.detach().cpu().tolist()
    v_list = g._v.detach().cpu().tolist()
    adj = [[] for _ in range(N)]
    for eid, (uu, vv) in enumerate(zip(u_list, v_list)):
        adj[uu].append((vv, eid))

    roots = [int(root)] if root is not None else list(range(N))
    dist_mat = [[-1] * N for _ in range(len(roots))]
    par_node = [[-1] * N for _ in range(len(roots))] if return_paths else None
    par_eid  = [[-1] * N for _ in range(len(roots))] if return_paths else None
    max_d = 0

    for ri, s in enumerate(roots):
        drow = dist_mat[ri]
        drow[s] = 0
        q = deque([s])
        while q:
            cur = q.popleft()
            dc = drow[cur] + 1
            for nxt, eid in adj[cur]:
                if drow[nxt] == -1:
                    drow[nxt] = dc
                    if dc > max_d:
                        max_d = dc
                    if return_paths:
                        par_node[ri][nxt] = cur
                        par_eid[ri][nxt] = eid
                    q.append(nxt)

    dist_t = torch.tensor(dist_mat, dtype=torch.long, device=dev)
    if root is not None:
        dist_t = dist_t[0]
    if not return_paths:
        return dist_t

    L = max(1, max_d)
    paths = [[[-1] * L for _ in range(N)] for _ in range(len(roots))]
    for ri, s in enumerate(roots):
        drow = dist_mat[ri]
        pn = par_node[ri]
        pe = par_eid[ri]
        for t in range(N):
            d = drow[t]
            if d > 0:
                cur = t
                k = d - 1
                while cur != s and k >= 0:
                    paths[ri][t][k] = pe[cur]
                    cur = pn[cur]
                    k -= 1
    path_t = torch.tensor(paths, dtype=torch.long, device=dev)
    if root is not None:
        path_t = path_t[0]
    return dist_t, path_t


def _batch_node_ids(g: DGLGraph, device):
    bnn = g._batch_num_nodes.to(device)
    return torch.repeat_interleave(torch.arange(bnn.numel(), device=device, dtype=torch.long), bnn)


def readout_nodes(g: DGLGraph, feat: str, weight=None, op="sum", ntype=None):
    x = g.ndata[feat]
    if weight is not None:
        w = g.ndata[weight]
        while w.dim() < x.dim():
            w = w.unsqueeze(-1)
        x = x * w
    bid = _batch_node_ids(g, x.device)
    return _scatter_to_nodes(x, bid, g.batch_size, op)


def sum_nodes(g, feat, weight=None, ntype=None):
    return readout_nodes(g, feat, weight=weight, op="sum", ntype=ntype)


def mean_nodes(g, feat, weight=None, ntype=None):
    return readout_nodes(g, feat, weight=weight, op="mean", ntype=ntype)


def max_nodes(g, feat, weight=None, ntype=None):
    return readout_nodes(g, feat, weight=weight, op="max", ntype=ntype)


def broadcast_nodes(g: DGLGraph, graph_feat: torch.Tensor, ntype=None):
    return torch.repeat_interleave(graph_feat, g._batch_num_nodes.to(graph_feat.device), dim=0)


def softmax_nodes(g: DGLGraph, feat: str, ntype=None):
    x = g.ndata[feat]
    bid = _batch_node_ids(g, x.device)
    mx = _scatter_to_nodes(x, bid, g.batch_size, "max")
    ex = torch.exp(x - mx[bid])
    denom = _scatter_to_nodes(ex, bid, g.batch_size, "sum").clamp(min=1e-12)
    return ex / denom[bid]


DGLHeteroGraph = DGLGraph
from . import function, nn, dataloading, data, ops, sparse, utils, backend  # noqa: E402,F401
__version__ = "2.4.0-puretorch-shim"
''',
    "function/__init__.py": r'''
class _MsgDesc:
    _is_dgl_builtin = True
    def __init__(self, op, lhs, rhs, out):
        self.op = op; self.lhs = lhs; self.rhs = rhs; self.out = out

class _RedDesc:
    _is_dgl_builtin = True
    def __init__(self, op, msg, out):
        self.op = op; self.msg = msg; self.out = out

def copy_u(u, out): return _MsgDesc("copy_u", u, None, out)
def copy_e(e, out): return _MsgDesc("copy_e", e, None, out)
def u_add_e(lhs, rhs, out): return _MsgDesc("u_add_e", lhs, rhs, out)
def u_mul_e(lhs, rhs, out): return _MsgDesc("u_mul_e", lhs, rhs, out)
def u_sub_e(lhs, rhs, out): return _MsgDesc("u_sub_e", lhs, rhs, out)
def u_add_v(lhs, rhs, out): return _MsgDesc("u_add_v", lhs, rhs, out)
def u_mul_v(lhs, rhs, out): return _MsgDesc("u_mul_v", lhs, rhs, out)
def u_sub_v(lhs, rhs, out): return _MsgDesc("u_sub_v", lhs, rhs, out)
def e_mul_v(lhs, rhs, out): return _MsgDesc("e_mul_v", lhs, rhs, out)
def v_mul_e(lhs, rhs, out): return _MsgDesc("v_mul_e", lhs, rhs, out)
def e_add_v(lhs, rhs, out): return _MsgDesc("e_add_v", lhs, rhs, out)
def v_add_e(lhs, rhs, out): return _MsgDesc("v_add_e", lhs, rhs, out)

def sum(msg, out): return _RedDesc("sum", msg, out)
def mean(msg, out): return _RedDesc("mean", msg, out)
def max(msg, out): return _RedDesc("max", msg, out)
def min(msg, out): return _RedDesc("min", msg, out)
''',
    "nn/__init__.py": r'''
from . import pytorch, functional
from .pytorch import *  # noqa: F401,F403
from ..utils import expand_as_pair, check_eq_shape  # noqa: F401
''',
    "nn/functional.py": r'''
import torch
from .. import _scatter_to_nodes


def edge_softmax(graph, logits, eids=None, norm_by="dst"):
    u, v = graph.edges()
    idx = v if norm_by == "dst" else u
    n = graph.num_nodes()
    mx = _scatter_to_nodes(logits, idx, n, "max")
    ex = torch.exp(logits - mx[idx])
    denom = _scatter_to_nodes(ex, idx, n, "sum").clamp(min=1e-12)
    return ex / denom[idx]
''',
    "nn/pytorch/__init__.py": r'''
from . import conv, glob, gt, utils
from .conv import *   # noqa: F401,F403
from .glob import *   # noqa: F401,F403
from .gt import *     # noqa: F401,F403
from .utils import *  # noqa: F401,F403
from ...utils import expand_as_pair, check_eq_shape  # noqa: F401
''',
    "nn/pytorch/utils/__init__.py": r'''
import torch
import torch.nn as nn


class Identity(nn.Module):
    def forward(self, x):
        return x


class Sequential(nn.Sequential):
    def forward(self, graph, *feats):
        x = feats[0] if len(feats) == 1 else feats
        for module in self:
            x = module(graph, x)
        return x


class JumpingKnowledge(nn.Module):
    def __init__(self, mode="cat", in_feats=None, num_layers=None):
        super().__init__()
        self.mode = mode
        if mode == "lstm":
            self.lstm = nn.LSTM(in_feats, (num_layers * in_feats) // 2, bidirectional=True, batch_first=True)
            self.att = nn.Linear(2 * ((num_layers * in_feats) // 2), 1)

    def forward(self, feat_list):
        if self.mode == "cat":
            return torch.cat(feat_list, dim=-1)
        if self.mode == "max":
            return torch.stack(feat_list, dim=-1).max(dim=-1)[0]
        x = torch.stack(feat_list, dim=1)
        alpha, _ = self.lstm(x)
        alpha = torch.softmax(self.att(alpha).squeeze(-1), dim=-1).unsqueeze(-1)
        return (x * alpha).sum(dim=1)
''',
    "nn/pytorch/conv/__init__.py": r'''
import torch
import torch.nn as nn
import torch.nn.functional as F
from .... import _scatter_to_nodes


class GINEConv(nn.Module):
    def __init__(self, apply_func=None, init_eps=0, learn_eps=False):
        super().__init__()
        self.apply_func = apply_func
        if learn_eps:
            self.eps = nn.Parameter(torch.FloatTensor([init_eps]))
        else:
            self.register_buffer("eps", torch.FloatTensor([init_eps]))

    def forward(self, graph, node_feat, edge_feat):
        src_f, dst_f = (node_feat, node_feat) if not isinstance(node_feat, tuple) else node_feat
        u, v = graph.edges()
        msg = F.relu(src_f[u] + edge_feat)
        agg = _scatter_to_nodes(msg, v, graph.num_nodes(), "sum")
        rst = (1.0 + self.eps) * dst_f + agg
        if self.apply_func is not None:
            rst = self.apply_func(rst)
        return rst


class GINConv(nn.Module):
    def __init__(self, apply_func=None, aggregator_type="sum", init_eps=0, learn_eps=False, activation=None):
        super().__init__()
        self.apply_func = apply_func
        self._aggregator_type = aggregator_type
        self.activation = activation
        if learn_eps:
            self.eps = nn.Parameter(torch.FloatTensor([init_eps]))
        else:
            self.register_buffer("eps", torch.FloatTensor([init_eps]))

    def forward(self, graph, feat, edge_weight=None):
        src_f, dst_f = (feat, feat) if not isinstance(feat, tuple) else feat
        u, v = graph.edges()
        msg = src_f[u] if edge_weight is None else src_f[u] * edge_weight.unsqueeze(-1)
        agg = _scatter_to_nodes(msg, v, graph.num_nodes(), self._aggregator_type)
        rst = (1.0 + self.eps) * dst_f + agg
        if self.apply_func is not None:
            rst = self.apply_func(rst)
        if self.activation is not None:
            rst = self.activation(rst)
        return rst


class GraphConv(nn.Module):
    def __init__(self, in_feats, out_feats, norm="both", weight=True, bias=True, activation=None, allow_zero_in_degree=False):
        super().__init__()
        self._in_feats = in_feats
        self._out_feats = out_feats
        self._norm = norm
        self.weight = nn.Parameter(torch.Tensor(in_feats, out_feats)) if weight else None
        self.bias = nn.Parameter(torch.Tensor(out_feats)) if bias else None
        self._activation = activation
        if self.weight is not None:
            nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, graph, feat, weight=None, edge_weight=None):
        u, v = graph.edges()
        h = feat
        if self._norm in ("both", "left"):
            degs = graph.out_degrees().to(h).clamp(min=1.0)
            h = h * torch.pow(degs, -0.5 if self._norm == "both" else -1.0).unsqueeze(-1)
        w = self.weight if weight is None else weight
        if w is not None:
            h = torch.matmul(h, w)
        msg = h[u] if edge_weight is None else h[u] * edge_weight.unsqueeze(-1)
        rst = _scatter_to_nodes(msg, v, graph.num_nodes(), "sum")
        if self._norm in ("both", "right"):
            degs = graph.in_degrees().to(rst).clamp(min=1.0)
            rst = rst * torch.pow(degs, -0.5 if self._norm == "both" else -1.0).unsqueeze(-1)
        if self.bias is not None:
            rst = rst + self.bias
        if self._activation is not None:
            rst = self._activation(rst)
        return rst


class GATConv(nn.Module):
    def __init__(self, in_feats, out_feats, num_heads, feat_drop=0.0, attn_drop=0.0, negative_slope=0.2, residual=False, activation=None, allow_zero_in_degree=False, bias=True):
        super().__init__()
        self._num_heads = num_heads
        self._out_feats = out_feats
        self.fc = nn.Linear(in_feats, out_feats * num_heads, bias=False)
        self.attn_l = nn.Parameter(torch.FloatTensor(1, num_heads, out_feats))
        self.attn_r = nn.Parameter(torch.FloatTensor(1, num_heads, out_feats))
        self.feat_drop = nn.Dropout(feat_drop)
        self.attn_drop = nn.Dropout(attn_drop)
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.bias = nn.Parameter(torch.zeros(num_heads * out_feats)) if bias else None
        self.activation = activation
        nn.init.xavier_normal_(self.attn_l)
        nn.init.xavier_normal_(self.attn_r)

    def forward(self, graph, feat, get_attention=False):
        h = self.fc(self.feat_drop(feat)).view(-1, self._num_heads, self._out_feats)
        u, v = graph.edges()
        el = (h * self.attn_l).sum(dim=-1, keepdim=True)
        er = (h * self.attn_r).sum(dim=-1, keepdim=True)
        e = self.leaky_relu(el[u] + er[v])
        mx = _scatter_to_nodes(e, v, graph.num_nodes(), "max")
        a = torch.exp(e - mx[v])
        denom = _scatter_to_nodes(a, v, graph.num_nodes(), "sum").clamp(min=1e-12)
        a = self.attn_drop(a / denom[v])
        rst = _scatter_to_nodes(h[u] * a, v, graph.num_nodes(), "sum")
        if self.bias is not None:
            rst = rst + self.bias.view(1, self._num_heads, self._out_feats)
        if self.activation is not None:
            rst = self.activation(rst)
        return (rst, a) if get_attention else rst


class GATv2Conv(GATConv):
    pass


class SAGEConv(nn.Module):
    def __init__(self, in_feats, out_feats, aggregator_type="mean", feat_drop=0.0, bias=True, norm=None, activation=None):
        super().__init__()
        self._aggre_type = aggregator_type
        self.feat_drop = nn.Dropout(feat_drop)
        self.fc_self = nn.Linear(in_feats, out_feats, bias=False)
        self.fc_neigh = nn.Linear(in_feats, out_feats, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_feats)) if bias else None
        self.activation = activation

    def forward(self, graph, feat):
        h = self.feat_drop(feat)
        u, v = graph.edges()
        neigh = _scatter_to_nodes(h[u], v, graph.num_nodes(), "mean" if self._aggre_type == "mean" else "sum")
        rst = self.fc_self(h) + self.fc_neigh(neigh)
        if self.bias is not None:
            rst = rst + self.bias
        if self.activation is not None:
            rst = self.activation(rst)
        return rst


class _StubConv(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
    def forward(self, *args, **kwargs):
        raise NotImplementedError(f"{self.__class__.__name__} called in pure-PyTorch DGL shim")


class NNConv(_StubConv): pass
class EdgeConv(_StubConv): pass
class RelGraphConv(_StubConv): pass
class EGATConv(_StubConv): pass
class PNAConv(_StubConv): pass
class GatedGraphConv(_StubConv): pass
class EdgeWeightNorm(_StubConv): pass
''',
    "nn/pytorch/glob/__init__.py": r'''
import torch
import torch.nn as nn
from .... import readout_nodes, softmax_nodes


class AvgPooling(nn.Module):
    def forward(self, graph, feat):
        with graph.local_scope():
            graph.ndata["h"] = feat
            return readout_nodes(graph, "h", op="mean")


class SumPooling(nn.Module):
    def forward(self, graph, feat):
        with graph.local_scope():
            graph.ndata["h"] = feat
            return readout_nodes(graph, "h", op="sum")


class MaxPooling(nn.Module):
    def forward(self, graph, feat):
        with graph.local_scope():
            graph.ndata["h"] = feat
            return readout_nodes(graph, "h", op="max")


class GlobalAttentionPooling(nn.Module):
    def __init__(self, gate_nn, feat_nn=None):
        super().__init__()
        self.gate_nn = gate_nn
        self.feat_nn = feat_nn

    def forward(self, graph, feat, get_attention=False):
        with graph.local_scope():
            gate = self.gate_nn(feat)
            graph.ndata["gate"] = gate
            gate = softmax_nodes(graph, "gate")
            h = self.feat_nn(feat) if self.feat_nn is not None else feat
            graph.ndata["r"] = h * gate
            out = readout_nodes(graph, "r", op="sum")
            return (out, gate) if get_attention else out


class WeightAndSum(nn.Module):
    def __init__(self, in_feats):
        super().__init__()
        self.atom_weighting = nn.Sequential(nn.Linear(in_feats, 1), nn.Sigmoid())

    def forward(self, g, feats):
        with g.local_scope():
            g.ndata["h"] = feats
            g.ndata["w"] = self.atom_weighting(feats)
            return readout_nodes(g, "h", "w", op="sum")


class Set2Set(nn.Module):
    def __init__(self, input_dim, n_iters, n_layers):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = 2 * input_dim
        self.n_iters = n_iters
        self.lstm = nn.LSTM(self.output_dim, input_dim, n_layers)

    def forward(self, graph, feat):
        B = graph.batch_size
        q_star = feat.new_zeros((B, self.output_dim))
        h = (feat.new_zeros((self.lstm.num_layers, B, self.input_dim)),
             feat.new_zeros((self.lstm.num_layers, B, self.input_dim)))
        for _ in range(self.n_iters):
            q, h = self.lstm(q_star.unsqueeze(0), h)
            q = q.squeeze(0)
            with graph.local_scope():
                graph.ndata["h"] = feat
                r = readout_nodes(graph, "h", op="mean")
            q_star = torch.cat([q, r], dim=-1)
        return q_star


class SortPooling(AvgPooling):
    def __init__(self, k):
        super().__init__()
        self.k = k


class SetTransformerEncoder(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
    def forward(self, *args, **kwargs):
        raise NotImplementedError("SetTransformerEncoder called in pure-PyTorch DGL shim")


class SetTransformerDecoder(SetTransformerEncoder):
    pass
''',
    "nn/pytorch/gt/__init__.py": r'''
"""Graphormer / Graph Transformer modules (replaced verbatim by official dmlc/dgl pure-PyTorch files when online)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .biased_mha import BiasedMHA
    from .graphormer import GraphormerLayer
    from .spatial_encoder import SpatialEncoder
    from .path_encoder import PathEncoder
    from .degree_encoder import DegreeEncoder
except Exception:
    class BiasedMHA(nn.Module):
        def __init__(self, feat_size, num_heads, bias=True, attn_bias_type="add", attn_drop=0.1):
            super().__init__()
            self.feat_size = feat_size
            self.num_heads = num_heads
            self.head_dim = feat_size // num_heads
            self.scaling = self.head_dim ** -0.5
            self.attn_bias_type = attn_bias_type
            self.q_proj = nn.Linear(feat_size, feat_size, bias=bias)
            self.k_proj = nn.Linear(feat_size, feat_size, bias=bias)
            self.v_proj = nn.Linear(feat_size, feat_size, bias=bias)
            self.out_proj = nn.Linear(feat_size, feat_size, bias=bias)
            self.dropout = nn.Dropout(p=attn_drop)

        def forward(self, ndata, attn_bias=None, attn_mask=None):
            B, N, _ = ndata.shape
            q = self.q_proj(ndata).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2) * self.scaling
            k = self.k_proj(ndata).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(ndata).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
            attn = torch.matmul(q, k.transpose(-2, -1))
            if attn_bias is not None:
                b = attn_bias.permute(0, 3, 1, 2) if attn_bias.shape[-1] == self.num_heads else attn_bias
                attn = attn + b if self.attn_bias_type == "add" else attn * b
            if attn_mask is not None:
                attn = attn.masked_fill(attn_mask.unsqueeze(1).unsqueeze(2).to(torch.bool), float("-inf"))
            attn = self.dropout(F.softmax(attn, dim=-1))
            out = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, self.feat_size)
            return self.out_proj(out)

    class GraphormerLayer(nn.Module):
        def __init__(self, feat_size, hidden_size, num_heads, attn_bias_type="add", norm_first=False, dropout=0.1, attn_dropout=0.1, activation=nn.ReLU()):
            super().__init__()
            self.norm_first = norm_first
            self.attn = BiasedMHA(feat_size=feat_size, num_heads=num_heads, attn_bias_type=attn_bias_type, attn_drop=attn_dropout)
            self.ffn = nn.Sequential(nn.Linear(feat_size, hidden_size), activation, nn.Dropout(p=dropout), nn.Linear(hidden_size, feat_size), nn.Dropout(p=dropout))
            self.dropout = nn.Dropout(p=dropout)
            self.attn_layer_norm = nn.LayerNorm(feat_size)
            self.ffn_layer_norm = nn.LayerNorm(feat_size)

        def forward(self, nfeat, attn_bias=None, attn_mask=None):
            res = nfeat
            x = self.attn_layer_norm(nfeat) if self.norm_first else nfeat
            x = res + self.dropout(self.attn(x, attn_bias=attn_bias, attn_mask=attn_mask))
            if not self.norm_first:
                x = self.attn_layer_norm(x)
            res = x
            y = self.ffn_layer_norm(x) if self.norm_first else x
            y = res + self.ffn(y)
            if not self.norm_first:
                y = self.ffn_layer_norm(y)
            return y

    class SpatialEncoder(nn.Module):
        def __init__(self, max_dist, num_heads=1):
            super().__init__()
            self.max_dist = max_dist
            self.num_heads = num_heads
            self.embedding_table = nn.Embedding(max_dist + 2, num_heads, padding_idx=0)

        def forward(self, dist):
            d = torch.clamp(dist, min=-1, max=self.max_dist) + 1
            return self.embedding_table(d)

    class DegreeEncoder(nn.Module):
        def __init__(self, max_degree, embedding_dim, direction="both"):
            super().__init__()
            self.direction = direction
            self.max_degree = max_degree
            if direction == "both":
                self.encoder1 = nn.Embedding(max_degree + 1, embedding_dim, padding_idx=0)
                self.encoder2 = nn.Embedding(max_degree + 1, embedding_dim, padding_idx=0)
            else:
                self.encoder = nn.Embedding(max_degree + 1, embedding_dim, padding_idx=0)

        def forward(self, degrees):
            if self.direction == "both":
                d1, d2 = degrees
                return self.encoder1(torch.clamp(d1, 0, self.max_degree)) + self.encoder2(torch.clamp(d2, 0, self.max_degree))
            return self.encoder(torch.clamp(degrees, 0, self.max_degree))

    class PathEncoder(nn.Module):
        def __init__(self, max_len, feat_dim, num_heads=1):
            super().__init__()
            self.max_len = max_len
            self.feat_dim = feat_dim
            self.num_heads = num_heads
            self.embedding_table = nn.Embedding(max_len * num_heads, feat_dim)

        def forward(self, dist, path_data):
            B, N, _, L, D = path_data.shape
            L_use = min(L, self.max_len)
            w = self.embedding_table.weight.view(self.max_len, self.num_heads, self.feat_dim)[:L_use]
            dot = torch.einsum("bnild,lhd->bnilh", path_data[:, :, :, :L_use, :], w)
            denom = torch.clamp(dist, min=1, max=L_use).unsqueeze(-1).to(dot.dtype)
            return dot.sum(dim=3) / denom
''',
    "dataloading/__init__.py": r'''
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate
from .. import DGLGraph, batch as dgl_batch


def _graph_collate(items):
    elem = items[0]
    if isinstance(elem, DGLGraph):
        return dgl_batch(items)
    if isinstance(elem, dict):
        return {k: _graph_collate([d[k] for d in items]) for k in elem}
    if isinstance(elem, tuple):
        return tuple(_graph_collate(list(x)) for x in zip(*items))
    if isinstance(elem, list):
        return [_graph_collate(list(x)) for x in zip(*items)]
    return default_collate(items)


class GraphDataLoader(DataLoader):
    def __init__(self, dataset, collate_fn=None, **kwargs):
        super().__init__(dataset, collate_fn=(collate_fn or _graph_collate), **kwargs)
''',
    "data/__init__.py": "class DGLDataset:\n    pass\n",
    "base.py": "from . import ALL\nclass DGLError(RuntimeError):\n    pass\n",
    "ops/__init__.py": "from ..nn.functional import edge_softmax  # noqa: F401\n",
    "sparse/__init__.py": "",
    "utils/__init__.py": r'''
class DGLError(RuntimeError):
    pass


def expand_as_pair(input_, g=None):
    if isinstance(input_, tuple):
        return input_
    if g is not None and getattr(g, "is_block", False):
        if isinstance(input_, dict):
            return input_, {k: v[: g.number_of_dst_nodes(k)] for k, v in input_.items()}
        return input_, input_[: g.number_of_dst_nodes()]
    return input_, input_


def check_eq_shape(input_):
    if isinstance(input_, tuple) and len(input_) == 2:
        if input_[0].shape[-1] != input_[1].shape[-1]:
            raise DGLError(f"Input feature sizes do not match: {input_[0].shape} vs {input_[1].shape}")
''',
    "backend/__init__.py": r'''
from . import pytorch
from .pytorch import *  # noqa: F401,F403

def backend_name():
    return "pytorch"

def is_enabled():
    return True
''',
    "backend/pytorch.py": r'''
"""Pure-PyTorch implementation of `dgl.backend.pytorch` (`dgl_F`) tensor ops."""
import numpy as np
import torch
import torch.nn.functional as F

data_type_dict = {
    "float16": torch.float16, "float32": torch.float32, "float64": torch.float64,
    "uint8": torch.uint8, "int8": torch.int8, "int16": torch.int16,
    "int32": torch.int32, "int64": torch.int64, "bool": torch.bool,
}
reverse_data_type_dict = {v: k for k, v in data_type_dict.items()}


def tensor(data, dtype=None):
    return torch.as_tensor(data, dtype=dtype)


def as_tensor(data, dtype=None):
    return torch.as_tensor(data, dtype=dtype)


def is_tensor(obj):
    return torch.is_tensor(obj)


def shape(input):
    return tuple(input.shape)


def ndim(input):
    return input.dim()


def dtype(input):
    return input.dtype


def context(input):
    return input.device


def cpu():
    return torch.device("cpu")


def copy_to(input, ctx, **kwargs):
    return input.to(ctx)


def astype(input, ty):
    return input.to(dtype=ty)


def asnumpy(input):
    return input.detach().cpu().numpy()


def zerocopy_to_numpy(input):
    return input.detach().cpu().numpy()


def zerocopy_from_numpy(np_array):
    return torch.from_numpy(np.asarray(np_array))


def full_1d(length, fill_value, dtype, ctx):
    return torch.full((int(length),), fill_value, dtype=dtype, device=ctx)


def zeros(shape_, dtype, ctx):
    return torch.zeros(shape_, dtype=dtype, device=ctx)


def ones(shape_, dtype, ctx):
    return torch.ones(shape_, dtype=dtype, device=ctx)


def arange(start, stop, dtype=torch.int64, ctx=None):
    return torch.arange(start, stop, dtype=dtype, device=ctx)


def cat(seq, dim=0):
    return torch.cat(seq, dim=dim)


def stack(seq, dim=0):
    return torch.stack(seq, dim=dim)


def split(input, sizes_or_sections, dim=0):
    return torch.split(input, sizes_or_sections, dim=dim)


def gather_row(data, row_index):
    return data[row_index]


def scatter_row(data, row_index, value):
    out = data.clone()
    out[row_index] = value
    return out


def narrow_row(x, start, stop):
    return x[start:stop]


def slice_axis(data, axis, begin, end):
    sl = [slice(None)] * data.dim()
    sl[axis] = slice(begin, end)
    return data[tuple(sl)]


def boolean_mask(x, mask):
    return x[mask]


def nonzero_1d(x):
    return torch.nonzero(x, as_tuple=False).reshape(-1)


def softmax(x, dim=-1):
    return F.softmax(x, dim=dim)


def pad_packed_tensor(input, lengths, value, l_min=None):
    """Packs `(sum(lengths), *feat)` into padded `(B, max_len, *feat)` filled with `value`."""
    if torch.is_tensor(lengths):
        lens = [int(v) for v in lengths.detach().cpu().tolist()]
    else:
        lens = [int(v) for v in lengths]
    B = len(lens)
    max_len = max(lens) if lens else 0
    if l_min is not None:
        max_len = max(max_len, int(l_min))
    out = input.new_full((B, max_len) + tuple(input.shape[1:]), value)
    off = 0
    for i, ln in enumerate(lens):
        if ln > 0:
            out[i, :ln] = input[off : off + ln]
            off += ln
    return out


def pack_padded_tensor(input, lengths):
    """Inverse of `pad_packed_tensor`: packs `(B, max_len, *feat)` -> `(sum(lengths), *feat)`."""
    if torch.is_tensor(lengths):
        lens = [int(v) for v in lengths.detach().cpu().tolist()]
    else:
        lens = [int(v) for v in lengths]
    parts = [input[i, :ln] for i, ln in enumerate(lens) if ln > 0]
    if not parts:
        return input.new_empty((0,) + tuple(input.shape[2:]))
    return torch.cat(parts, dim=0)


def __getattr__(name):
    return getattr(torch, name)
''',
}


def _gl_clean_and_centroid(mzs_raw, ints_raw, max_peaks=60, min_rel_int=0.002, merge_da=0.015, max_mz=3000.0):
    mzs  = np.asarray(mzs_raw, dtype=np.float32).reshape(-1)
    ints = np.asarray(ints_raw, dtype=np.float32).reshape(-1)
    L = min(mzs.size, ints.size)
    if L == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    mzs, ints = mzs[:L], ints[:L]
    ok = np.isfinite(mzs) & np.isfinite(ints) & (mzs > 0.0) & (ints > 0.0)
    if not np.any(ok):
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    mzs, ints = mzs[ok], ints[ok]
    imax = float(np.max(ints))
    if imax <= 0.0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    if imax > 1.001 or imax < 0.999:
        ints = ints / imax
    mask = (ints >= min_rel_int) & (mzs > 0.0) & (mzs < max_mz)
    mzs, ints = mzs[mask], ints[mask]
    if mzs.size == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    pre_cap = max_peaks * 2
    if mzs.size > pre_cap:
        top_i = np.argpartition(ints, -pre_cap)[-pre_cap:]
        mzs, ints = mzs[top_i], ints[top_i]
    order = np.argsort(ints)[::-1]
    mzs, ints = mzs[order], ints[order]
    kept_mz, kept_int = [], []
    for mz_v, in_v in zip(mzs.tolist(), ints.tolist()):
        merged = False
        for j in range(len(kept_mz)):
            if abs(mz_v - kept_mz[j]) <= merge_da:
                kept_int[j] += in_v
                merged = True
                break
        if not merged:
            kept_mz.append(mz_v)
            kept_int.append(in_v)
            if len(kept_mz) >= max_peaks:
                break
    km = np.asarray(kept_mz, dtype=np.float32)
    ki = np.asarray(kept_int, dtype=np.float32)
    ki /= (float(ki.max()) + 1e-12)
    s_ord = np.argsort(km)
    return km[s_ord], ki[s_ord]


def _gl_prep_weights_1d(mzs, ints):
    if len(mzs) == 0:
        z = np.empty(0, dtype=np.float32)
        return z, z
    w  = np.maximum(ints.astype(np.float32), 0.0)
    sq = np.sqrt(w)
    l2 = sq / max(float(np.linalg.norm(sq)), 1e-12)
    p  = w / max(float(w.sum()), 1e-12)
    hr = float(-np.sum(np.where(p > 1e-12, p * np.log(np.maximum(p, 1e-12)), 0.0)))
    if hr < 3.0:
        pwr = 0.25 + 0.25 * hr
        pw  = np.where(p > 0.0, np.power(np.maximum(p, 1e-12), pwr), 0.0)
        p   = pw / max(float(pw.sum()), 1e-12)
    return l2.astype(np.float32), p.astype(np.float32)


def _gl_compare_obs_vs_sim(obs_mz, obs_int, sim_mz, sim_int, raw_mz, tol_da=0.015, mask_da=1.50):
    if len(obs_mz) == 0 or len(sim_mz) == 0:
        return 0.0, 0.0, 0.0, 0

    def _pair(qm, qi, sm, si):
        if len(qm) == 0 or len(sm) == 0:
            return 0.0, 0.0, 0
        ql2, qep = _gl_prep_weights_1d(qm, qi)
        sl2, sep = _gl_prep_weights_1d(sm, si)
        diff = np.abs(sm[:, None] - qm[None, :])
        best_s = np.argmin(diff, axis=0)
        min_d  = diff[best_s, np.arange(len(qm))]
        ok     = min_d <= tol_da
        if not np.any(ok):
            return 0.0, 0.0, 0
        cos_v = float(np.clip(np.sum(ql2[ok] * sl2[best_s[ok]]), 0.0, 1.0))
        a, b  = qep[ok], sep[best_s[ok]]
        ab    = a + b
        term  = (
            ab * np.log(np.maximum(ab, 1e-12))
            - a * np.log(np.maximum(a, 1e-12))
            - b * np.log(np.maximum(b, 1e-12))
        )
        ent_v = float(np.clip(np.sum(term) / math.log(4.0), 0.0, 1.0))
        return ent_v, cos_v, int(np.sum(ok))

    _, cos_raw, _ = _pair(obs_mz, obs_int, sim_mz, sim_int)
    om, oi = _t0_mask_precursor(obs_mz, obs_int, raw_mz, mask_da)
    sm, si = _t0_mask_precursor(sim_mz, sim_int, raw_mz, mask_da)
    ent_m, cos_m, n_m = _pair(om, oi, sm, si)
    return ent_m, cos_m, cos_raw, n_m


def _ice_parse_preds_hdf5(out_dir, max_peaks=60, debug_dump=False):
    """
    Universal parser for official `ICEBERG 2.1` `preds.hdf5`:
      - Handles BOTH `(K, 2)` float32 peak arrays (`f` / `spec`) AND separate `masses` + `spec`/`intens`
        arrays (e.g., `(N_frags, 13)` H-shift matrices) AND sparse binned spectra!
      - If `debug_dump=True`, prints the exact HDF5 dataset tree & sample values for `cand_0000000`!
    """
    import h5py
    preds = {}
    dumped = False
    for hp in sorted(glob.glob(os.path.join(out_dir, "**", "*.h*5"), recursive=True)):
        with h5py.File(hp, "r") as hf:
            by_sid = defaultdict(dict)
            def _visit(name, obj):
                nonlocal dumped
                if "__predspec_manifest__" in name or "manifest" in name.lower():
                    return
                if not isinstance(obj, h5py.Dataset):
                    return
                m_sid = re.search(r"(cand_\d{7})", name)
                if not m_sid:
                    return
                sid = m_sid.group(1)
                leaf = name.rsplit("/", 1)[-1]
                by_sid[sid][leaf] = (name, obj)
                if debug_dump and sid == "cand_0000000":
                    arr = obj[:]
                    sample_s = np.array2string(arr.ravel()[:12], precision=4, suppress_small=True)
                    print(f"    [H5-DEBUG] {name} | shape={arr.shape} | dtype={arr.dtype} | min={float(np.min(arr)) if arr.size else 0:.4g} | max={float(np.max(arr)) if arr.size else 0:.4g} | head={sample_s}")
                    dumped = True

            hf.visititems(_visit)
            for sid, dmap in by_sid.items():
                # Case 1: Paired `masses` + `spec`/`inten` arrays (ICEBERG raw H-shift outputs!)
                m_obj = None; s_obj = None
                for k_l, (_, o_l) in dmap.items():
                    kl = k_l.lower()
                    if kl in ("masses", "m", "mz", "mzs") and o_l.dtype != np.uint8:
                        m_obj = o_l
                    elif kl in ("spec", "inten", "intens", "intensities", "s") and o_l.dtype != np.uint8:
                        s_obj = o_l
                if m_obj is not None and s_obj is not None and m_obj.shape == s_obj.shape:
                    m_a = m_obj[:].ravel().astype(np.float32)
                    s_a = s_obj[:].ravel().astype(np.float32)
                    sp_out = _gl_clean_and_centroid(m_a, s_a, max_peaks=max_peaks)
                    if len(sp_out[0]) > 0:
                        preds[sid] = sp_out
                        continue
                # Case 2: Standard `(K, 2)` float32 peak table (`f` dataset — same as GLACIER!)
                for k_l, (_, o_l) in dmap.items():
                    if k_l == "u" or o_l.dtype == np.uint8:
                        continue
                    if o_l.ndim == 2 and o_l.shape[1] == 2:
                        arr = o_l[:]
                        sp_out = _gl_clean_and_centroid(arr[:, 0], arr[:, 1], max_peaks=max_peaks)
                        if len(sp_out[0]) > 0:
                            prev = preds.get(sid)
                            if prev is None or len(sp_out[0]) >= len(prev[0]):
                                preds[sid] = sp_out
    return preds



# ==============================================================================
# [7.4/9] MILESTONE 8 ENGINES: `Analog N12` + `MetFrag-Lite` + `CASMI-FwdSpec-M7`
# ==============================================================================


# ==============================================================================
# [2/5] OFFLINE `ICEBERG 2.1` ENVIRONMENT, ADDUCT PROBE, & `--adduct-shift` AUTO-CALIB
# ==============================================================================
def setup_iceberg_offline_env():
    """
    Reuses our battle-tested `glacier_py_shims` (`dgl` + pure-PyTorch GPU `torch_scatter`
    + offline wheels from `build-glacier-offline-bundle`) and binds official `ICEBERG 2.1`
    (`iceberg_gen.ckpt`, `iceberg_inten.ckpt`, `ms-pred/src/ms_pred/iceberg/predict_smis.py`)!
    """
    gen_ckpt = find_file_walk(["/kaggle/input/notebooks/lorenzopedrini/build-iceberg-offline-bundle/iceberg_offline_bundle/iceberg_gen.ckpt"], "iceberg_gen.ckpt")
    int_ckpt = find_file_walk(["/kaggle/input/notebooks/lorenzopedrini/build-iceberg-offline-bundle/iceberg_offline_bundle/iceberg_inten.ckpt"], "iceberg_inten.ckpt")
    if not (gen_ckpt and int_ckpt):
        raise FileNotFoundError(f"Missing ICEBERG checkpoints! gen={gen_ckpt}, inten={int_ckpt}")

    # Prefer `ms-pred` from `iceberg_offline_bundle` (latest ICEBERG 2.1 branch!)
    repo_dir = None
    for cand in [
        os.path.join(os.path.dirname(gen_ckpt), "ms-pred"),
        *sorted(glob.glob("/kaggle/input/**/iceberg_offline_bundle/ms-pred", recursive=True)),
        *sorted(glob.glob("/kaggle/input/**/ms-pred", recursive=True)),
    ]:
        if cand and os.path.isfile(os.path.join(cand, "src", "ms_pred", "iceberg", "predict_smis.py")):
            repo_dir = cand
            break
    assert repo_dir is not None, "Could not locate `ms-pred/src/ms_pred/iceberg/predict_smis.py`!"
    pred_script = os.path.join(repo_dir, "src", "ms_pred", "iceberg", "predict_smis.py")
    print(f"[ICEBERG ASSETS] Repo={repo_dir}")
    print(f"  • GEN  : {gen_ckpt} ({os.path.getsize(gen_ckpt)/(1024**2):.2f} MB)")
    print(f"  • INTEN: {int_ckpt} ({os.path.getsize(int_ckpt)/(1024**2):.2f} MB)")

    shim_dir = os.path.join(CFG["OUT_DIR"], "iceberg_py_shims")
    os.makedirs(shim_dir, exist_ok=True)

    # Install offline wheels (`LinSATNet`, `pygmtools`, `pubchempy`, `msbuddy`) from attached bundle
    for pkg_imp, whl_pats in [
        ("LinSATNet",     ("*linsat*.whl", "*LinSAT*.whl")),
        ("pygmtools",     ("pygmtools*.whl",)),
        ("pubchempy",     ("pubchempy*.whl",)),
        ("msbuddy",       ("msbuddy*.whl",)),
    ]:
        try:
            __import__(pkg_imp)
            continue
        except ImportError:
            pass
        found_whls = []
        for pat in whl_pats:
            found_whls.extend(glob.glob(f"/kaggle/input/**/{pat}", recursive=True))
        found_whls = sorted(set(found_whls))
        if found_whls:
            py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
            m_py = [w for w in found_whls if py_tag in os.path.basename(w)]
            w_use = m_py[0] if m_py else found_whls[0]
            rc_w = subprocess.call([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", w_use])
            print(f"  [ICEBERG WHEEL] {pkg_imp} <- {os.path.basename(w_use)} (rc={rc_w})")

    # Write pure-PyTorch GPU `torch_scatter` package shim (all dtypes: float/int64/int32/uint8/bool + composite!)
    if os.path.isfile(os.path.join(shim_dir, "torch_scatter.py")):
        os.remove(os.path.join(shim_dir, "torch_scatter.py"))
    ts_pkg = os.path.join(shim_dir, "torch_scatter")
    os.makedirs(os.path.join(ts_pkg, "composite"), exist_ok=True)
    ts_code = (
        "import torch\n"
        "def _bcast(index, src, dim):\n"
        "    if index.dim() == 1 and src.dim() > 1:\n"
        "        sh = [1] * src.dim(); sh[dim] = index.size(0)\n"
        "        return index.view(*sh).expand_as(src)\n"
        "    return index.expand_as(src)\n"
        "def _dim_sz(src, index, dim, dim_size, out):\n"
        "    if out is not None: return out.size(dim)\n"
        "    if dim_size is not None: return int(dim_size)\n"
        "    return int(index.max().item()) + 1 if index.numel() else 0\n"
        "def scatter_sum(src, index, dim=-1, out=None, dim_size=None):\n"
        "    dim = dim if dim >= 0 else src.dim() + dim\n"
        "    idx = _bcast(index.long(), src, dim)\n"
        "    if out is None:\n"
        "        sz = list(src.shape); sz[dim] = _dim_sz(src, index, dim, dim_size, None)\n"
        "        out = torch.zeros(sz, dtype=src.dtype, device=src.device)\n"
        "    return out.scatter_add_(dim, idx, src)\n"
        "scatter_add = scatter_sum\n"
        "def scatter_mul(src, index, dim=-1, out=None, dim_size=None):\n"
        "    dim = dim if dim >= 0 else src.dim() + dim\n"
        "    idx = _bcast(index.long(), src, dim)\n"
        "    if out is None:\n"
        "        sz = list(src.shape); sz[dim] = _dim_sz(src, index, dim, dim_size, None)\n"
        "        out = torch.ones(sz, dtype=src.dtype, device=src.device)\n"
        "    return out.scatter_reduce_(dim, idx, src, reduce='prod', include_self=True)\n"
        "def scatter_mean(src, index, dim=-1, out=None, dim_size=None):\n"
        "    dim = dim if dim >= 0 else src.dim() + dim\n"
        "    s = scatter_sum(src, index, dim=dim, out=out, dim_size=dim_size)\n"
        "    c = scatter_sum(torch.ones_like(src), index, dim=dim, dim_size=s.size(dim))\n"
        "    return s / c.clamp(min=1)\n"
        "def _scatter_ext(src, index, dim, out, dim_size, is_max):\n"
        "    dim = dim if dim >= 0 else src.dim() + dim\n"
        "    idx = _bcast(index.long(), src, dim)\n"
        "    dsz = _dim_sz(src, index, dim, dim_size, out)\n"
        "    sz  = list(src.shape); sz[dim] = dsz\n"
        "    has_out = (out is not None)\n"
        "    if not has_out:\n"
        "        if src.is_floating_point(): init = float('-inf') if is_max else float('inf')\n"
        "        elif src.dtype == torch.bool: init = False if is_max else True\n"
        "        else: init = torch.iinfo(src.dtype).min if is_max else torch.iinfo(src.dtype).max\n"
        "        base = torch.full(sz, init, dtype=src.dtype, device=src.device)\n"
        "    else:\n"
        "        base = out\n"
        "    mode = 'amax' if is_max else 'amin'\n"
        "    res = base.scatter_reduce(dim, idx, src, reduce=mode, include_self=has_out)\n"
        "    if not has_out and src.numel() > 0:\n"
        "        cnt = scatter_sum(torch.ones_like(src, dtype=torch.long), index, dim=dim, dim_size=dsz)\n"
        "        res = torch.where(cnt > 0, res, torch.zeros_like(res))\n"
        "        nsel = src.size(dim)\n"
        "        pos  = torch.arange(nsel, dtype=torch.long, device=src.device)\n"
        "        psh  = [1] * src.dim(); psh[dim] = nsel\n"
        "        pos  = pos.view(*psh).expand_as(src)\n"
        "        cpos = torch.where(src == res.gather(dim, idx), pos, torch.full_like(pos, nsel))\n"
        "        arg  = torch.full(sz, nsel, dtype=torch.long, device=src.device)\n"
        "        arg.scatter_reduce_(dim, idx, cpos, reduce='amin', include_self=True)\n"
        "    elif has_out and src.numel() > 0:\n"
        "        nsel = src.size(dim)\n"
        "        pos  = torch.arange(nsel, dtype=torch.long, device=src.device)\n"
        "        psh  = [1] * src.dim(); psh[dim] = nsel\n"
        "        pos  = pos.view(*psh).expand_as(src)\n"
        "        cpos = torch.where(src == res.gather(dim, idx), pos, torch.full_like(pos, nsel))\n"
        "        arg  = torch.full(sz, nsel, dtype=torch.long, device=src.device)\n"
        "        arg.scatter_reduce_(dim, idx, cpos, reduce='amin', include_self=True)\n"
        "    else:\n"
        "        if not has_out: res = torch.zeros(sz, dtype=src.dtype, device=src.device)\n"
        "        arg = torch.full(sz, src.size(dim), dtype=torch.long, device=src.device)\n"
        "    if has_out: out.copy_(res)\n"
        "    return res, arg\n"
        "def scatter_max(src, index, dim=-1, out=None, dim_size=None):\n"
        "    return _scatter_ext(src, index, dim, out, dim_size, True)\n"
        "def scatter_min(src, index, dim=-1, out=None, dim_size=None):\n"
        "    return _scatter_ext(src, index, dim, out, dim_size, False)\n"
        "def scatter_softmax(src, index, dim=-1, dim_size=None):\n"
        "    dim = dim if dim >= 0 else src.dim() + dim\n"
        "    dsz = _dim_sz(src, index, dim, dim_size, None)\n"
        "    mx, _ = scatter_max(src, index, dim=dim, dim_size=dsz)\n"
        "    idx = _bcast(index.long(), src, dim)\n"
        "    ex = torch.exp(src - mx.gather(dim, idx))\n"
        "    sm = scatter_sum(ex, index, dim=dim, dim_size=dsz).clamp(min=1e-12)\n"
        "    return ex / sm.gather(dim, idx)\n"
        "def scatter_log_softmax(src, index, dim=-1, dim_size=None):\n"
        "    return torch.log(scatter_softmax(src, index, dim=dim, dim_size=dim_size).clamp(min=1e-12))\n"
        "def scatter(src, index, dim=-1, out=None, dim_size=None, reduce='sum'):\n"
        "    if reduce in ('sum', 'add'): return scatter_sum(src, index, dim, out, dim_size)\n"
        "    if reduce in ('mul', 'prod'): return scatter_mul(src, index, dim, out, dim_size)\n"
        "    if reduce == 'mean': return scatter_mean(src, index, dim, out, dim_size)\n"
        "    if reduce in ('max', 'amax'): return scatter_max(src, index, dim, out, dim_size)[0]\n"
        "    if reduce in ('min', 'amin'): return scatter_min(src, index, dim, out, dim_size)[0]\n"
        "    return scatter_sum(src, index, dim, out, dim_size)\n"
    )
    with open(os.path.join(ts_pkg, "__init__.py"), "w", encoding="utf-8") as f:
        f.write(ts_code)
    with open(os.path.join(ts_pkg, "composite", "__init__.py"), "w", encoding="utf-8") as f:
        f.write("from .. import scatter_softmax, scatter_log_softmax\n")

    dgl_root = os.path.join(shim_dir, "dgl")
    for rel_p, body in _DGL_SHIM_FILES.items():
        full_p = os.path.join(dgl_root, rel_p)
        os.makedirs(os.path.dirname(full_p), exist_ok=True)
        with open(full_p, "w", encoding="utf-8") as f:
            f.write(body)

    # Copy official `gt_official` files if attached
    gt_dst = os.path.join(dgl_root, "nn", "pytorch", "gt")
    os.makedirs(gt_dst, exist_ok=True)
    n_gt = 0
    for fn in ("biased_mha.py", "graphormer.py", "spatial_encoder.py", "path_encoder.py", "degree_encoder.py"):
        hits = sorted(glob.glob(f"/kaggle/input/**/gt_official/{fn}", recursive=True))
        if hits:
            shutil.copy2(hits[0], os.path.join(gt_dst, fn))
            n_gt += 1

    def _write_noop_stub(mod_path):
        parts = mod_path.split(".")
        cur = shim_dir
        for i, pn in enumerate(parts):
            if i < len(parts) - 1:
                cur = os.path.join(cur, pn)
                os.makedirs(cur, exist_ok=True)
                ip = os.path.join(cur, "__init__.py")
                if not os.path.isfile(ip):
                    open(ip, "w", encoding="utf-8").write("class _NoOp:\n    def __call__(self,*a,**k): return self\n    def __getattr__(self,_): return self\ndef __getattr__(n): return _NoOp()\n")
            else:
                tgt = os.path.join(cur, pn, "__init__.py") if os.path.isdir(os.path.join(cur, pn)) else os.path.join(cur, f"{pn}.py")
                open(tgt, "w", encoding="utf-8").write("class _NoOp:\n    def __call__(self,*a,**k): return self\n    def __getattr__(self,_): return self\n    def __enter__(self): return self\n    def __exit__(self,*a): return False\ndef __getattr__(n): return _NoOp()\n")

    for mn in ("cairosvg", "ipdb", "pubchempy", "msbuddy", "async_timeout", "aiohttp", "easydict", "appdirs", "py7zr", "rarfile"):
        try:
            __import__(mn)
        except ImportError:
            _write_noop_stub(mn)

    # Write `sitecustomize.py` in `shim_dir` so EVERY Python subprocess (main + DataLoader workers)
    # automatically loads PyTorch <2.6 Lightning checkpoints (`weights_only=False`)!
    with open(os.path.join(shim_dir, "sitecustomize.py"), "w", encoding="utf-8") as f_sc:
        f_sc.write(
            "import os\n"
            "os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'\n"
            "try:\n"
            "    import torch\n"
            "    _orig_tl = torch.load\n"
            "    def _tl_compat(*a, **kw):\n"
            "        kw['weights_only'] = False\n"
            "        return _orig_tl(*a, **kw)\n"
            "    torch.load = _tl_compat\n"
            "except Exception:\n"
            "    pass\n"
        )
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

    extra_paths = [shim_dir, os.path.join(repo_dir, "src")]
    for ep in reversed(extra_paths):
        if ep not in sys.path:
            sys.path.insert(0, ep)
    prev_pp = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = os.pathsep.join(extra_paths + ([prev_pp] if prev_pp else []))
    print(f"  [ICEBERG SHIMS READY] {shim_dir} (gt_modules={n_gt}/5)")

    # Preflight import & auto-stub any missing peripheral modules
    core_prot = {"torch", "numpy", "scipy", "pandas", "rdkit", "h5py", "dgl", "pytorch_lightning", "ms_pred"}
    pf_code = (
        "import torch, dgl, torch_scatter, ms_pred.iceberg.gen_model, ms_pred.iceberg.inten_model, ms_pred.common as C; "
        "dev = 'cuda' if torch.cuda.is_available() else 'cpu'; "
        "_ = torch_scatter.scatter_sum(torch.ones(2, device=dev), torch.zeros(2, dtype=torch.long, device=dev)); "
        "_ = torch_scatter.scatter_min(torch.tensor([3, 1], dtype=torch.long, device=dev), torch.zeros(2, dtype=torch.long, device=dev)); "
        "_g = dgl.graph(([0, 1, 2], [1, 2, 0]), num_nodes=3).to(dev); _g.ndata['h'] = torch.tensor([[1.0], [2.0], [3.0]], device=dev); "
        "_g.apply_edges(lambda e: {'m': e.src['h'] * 10.0}, torch.tensor([0, 2], device=dev)); "
        "_g.apply_edges(lambda e: {'m': e.src['h'] * 100.0}, torch.tensor([1], device=dev)); "
        "assert _g.edata['m'].squeeze(-1).tolist() == [10.0, 200.0, 30.0], 'apply_edges subset failed'; "
        "print('ICEBERG_PREFLIGHT_OK', sorted(list(C.ion2onehot_pos.keys())))"
    )
    for attempt in range(1, 9):
        r = subprocess.run([sys.executable, "-c", pf_code], capture_output=True, text=True)
        if r.returncode == 0 and "ICEBERG_PREFLIGHT_OK" in r.stdout:
            print(f"  [ICEBERG PREFLIGHT PASSED (attempt {attempt})] {r.stdout.strip()}")
            break
        err = r.stderr + "\n" + r.stdout
        m = re.search(r"ModuleNotFoundError:\s+No module named ['\"]([^'\"]+)['\"]", err)
        if not m or m.group(1).split(".")[0] in core_prot:
            raise RuntimeError(f"ICEBERG preflight failed:\n{err[-1500:]}")
        miss = m.group(1)
        alt_whls = sorted(glob.glob(f"/kaggle/input/**/{miss.split('.')[0]}*.whl", recursive=True))
        if alt_whls:
            subprocess.call([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", alt_whls[0]])
        else:
            _write_noop_stub(miss)
            print(f"  [ICEBERG PREFLIGHT] Stubbed peripheral `{miss}`")

    # Inspect `--help` flags of `predict_smis.py`
    r_h = subprocess.run([sys.executable, pred_script, "--help"], capture_output=True, text=True)
    help_txt = r_h.stdout + "\n" + r_h.stderr
    cli_flags = set(re.findall(r"--[a-z0-9\-]+", help_txt))
    print(f"  [ICEBERG CLI FLAGS] {sorted(cli_flags)}")

    # Probe exact supported adducts & instruments directly from `ms_pred.common`
    import ms_pred.common as ms_common
    import dgl as _dgl_chk
    # Static scan of all `dgl.<attr>` calls in `iceberg/` & `nn_utils/` so zero shim attrs are missed!
    used_dgl = set()
    for p_py in glob.glob(os.path.join(repo_dir, "src", "ms_pred", "**", "*.py"), recursive=True):
        if "iceberg" in p_py or "nn_utils" in p_py:
            try:
                used_dgl.update(re.findall(r"\bdgl\.([a-zA-Z_][a-zA-Z0-9_]*)", open(p_py, encoding="utf-8", errors="ignore").read()))
            except Exception:
                pass
    miss_dgl = sorted(a for a in used_dgl if not hasattr(_dgl_chk, a))
    print(f"  [DGL SHIM AUDIT] Used={len(used_dgl)} attrs | Missing={miss_dgl}")

    # Restrict directly to checkpoint-declared supported adducts via `validate_adducts`!
    import ms_pred.iceberg.gen_model as _ice_gm
    supp_ions = {"[M+H]+", "[M+Na]+"}
    try:
        _tm = _ice_gm.FragGNN.load_from_checkpoint(gen_ckpt, map_location="cpu")
        ok_ions = set()
        for _ion in ("[M+H]+", "[M+Na]+", "[M-H]-", "[M+NH4]+", "[M+K]+", "[M+H-H2O]+", "[M+Cl]-", "[M+CHO2]-"):
            try:
                _tm.validate_adducts({_ion})
                ok_ions.add(_ion)
            except Exception:
                pass
        if ok_ions:
            supp_ions = ok_ions
        del _tm
        gc.collect()
    except Exception as _ev:
        print(f"  [ICEBERG ADDUCT PROBE WARN] {_ev} -> using {{'[M+H]+', '[M+Na]+'}}")
    supp_insts = set(getattr(ms_common, "instrument2onehot_pos", {"Orbitrap": 0, "QTOF": 1}).keys())
    print(f"  [ICEBERG SUPPORTED ADDUCTS] {sorted(supp_ions)}")
    print(f"  [ICEBERG SUPPORTED INSTS  ] {sorted(supp_insts)}")
    return repo_dir, gen_ckpt, int_ckpt, pred_script, cli_flags, supp_ions, supp_insts


def _norm_ice_adduct(add_raw, supp_ions):
    s = str(add_raw).strip() if add_raw is not None else ""
    alias = {
        "[M+H]+": "[M+H]+", "M+H": "[M+H]+", "[M+H]1+": "[M+H]+",
        "[M+Na]+": "[M+Na]+", "M+Na": "[M+Na]+", "[M+Na]1+": "[M+Na]+",
        "[M-H]-": "[M-H]-", "M-H": "[M-H]-", "[M-H]1-": "[M-H]-",
        "[M+NH4]+": "[M+NH4]+", "[M+K]+": "[M+K]+", "[M+H-H2O]+": "[M+H-H2O]+",
        "[M+Cl]-": "[M+Cl]-", "[M+HCOO]-": "[M+HCOO]-", "[M+FA-H]-": "[M+HCOO]-",
    }
    n = alias.get(s, s)
    if n in supp_ions:
        return n
    if s in supp_ions:
        return s
    return None


def _norm_ice_inst(inst_raw, supp_insts):
    s = str(inst_raw).lower() if inst_raw is not None else ""
    if ("orbi" in s or "ft" in s or "hcd" in s) and "Orbitrap" in supp_insts:
        return "Orbitrap"
    if "tof" in s and "QTOF" in supp_insts:
        return "QTOF"
    for pref in ("Orbitrap", "QTOF", "FTICR", "unknown"):
        if pref in supp_insts:
            return pref
    return sorted(supp_insts)[0] if supp_insts else "Orbitrap"


def run_iceberg_batch(triples_list, pred_script, gen_ckpt, int_ckpt, cli_flags, device, adduct_shift=True, perm_inv="0", debug_dump=False):
    """
    Runs official `src/ms_pred/iceberg/predict_smis.py` in chunks of `ICEBERG_CHUNK_SIZE`
    over `triples_list = [(smi, ik14, ion, ce_bin, inst, prec_mz), ...]`.
    Returns `sim_cache[(smi, ion, ce_bin, inst)] = (mz_arr, int_arr)`.
    """
    sim_cache = {}
    if not triples_list:
        return sim_cache

    chunk_sz = int(CFG["ICEBERG_CHUNK_SIZE"])
    n_tot = len(triples_list)
    n_chunks = (n_tot + chunk_sz - 1) // chunk_sz
    t_all = time.time()

    # Invoke `predict_smis.py` directly (sitecustomize.py patches `torch.load` cleanly in main & workers!)
    # Use `--num-cpu-workers 0` to avoid fork/spawn multiprocessing issues on CUDA + `-W ignore::SyntaxWarning`
    env_sub = os.environ.copy()
    env_sub["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    env_sub["DGL_SHIM_PERM_INV"] = str(perm_inv)

    for ci in range(n_chunks):
        sub = triples_list[ci * chunk_sz : (ci + 1) * chunk_sz]
        work_dir = tempfile.mkdtemp(prefix=f"ice_c{ci}_")
        try:
            in_tsv  = os.path.join(work_dir, "candidates.tsv")
            out_dir = os.path.join(work_dir, "preds")
            os.makedirs(out_dir, exist_ok=True)
            id_to_key = {}
            rows = []
            for j, (smi, ik14, ion, ce_bin, inst, pmz) in enumerate(sub):
                sid = f"cand_{j:07d}"
                id_to_key[sid] = (smi, ion, ce_bin, inst)
                rows.append({
                    "spec": sid,
                    "name": sid,
                    "smiles": smi,
                    "inchikey": ik14 if ik14 else f"IK{j:012d}",
                    "ionization": ion,
                    "collision_energies": f"[{float(ce_bin):.1f}]",
                    "instrument": inst,
                    "precursor": float(pmz),
                    "precursor_mz": float(pmz),
                })
            pd.DataFrame(rows).to_csv(in_tsv, sep="\t", index=False)

            cmd = [
                sys.executable, "-W", "ignore::SyntaxWarning", pred_script,
                "--gen-checkpoint", gen_ckpt,
                "--inten-checkpoint", int_ckpt,
                "--dataset-labels", in_tsv,
                "--save-dir", out_dir,
                "--out-name", "preds.hdf5",
                "--batch-size", str(CFG["ICEBERG_BATCH_SIZE"]),
                "--num-cpu-workers", "0",
                "--num-gpu-workers", "0",
                "--max-nodes", str(CFG["ICEBERG_MAX_NODES"]),
                "--threshold", "0.0",
            ]
            if "--subset-datasets" in cli_flags:
                cmd.extend(["--subset-datasets", "none"])
            if "--sparse-out" in cli_flags:
                cmd.extend(["--sparse-out", "--sparse-k", str(CFG["ICEBERG_MAX_PEAKS"])])
            if adduct_shift and "--adduct-shift" in cli_flags:
                cmd.append("--adduct-shift")
            if device.type == "cuda":
                cmd.append("--gpu")

            t_c = time.time()
            res = subprocess.run(cmd, capture_output=True, text=True, env=env_sub)
            if res.returncode != 0:
                print(f"  [ICEBERG CHUNK {ci+1}/{n_chunks} ERR] rc={res.returncode}:")
                if res.stdout.strip():
                    print("  --- STDOUT ---\n" + res.stdout[-1500:])
                if res.stderr.strip():
                    print("  --- STDERR ---\n" + res.stderr[-2500:])
                log_p = os.path.join(out_dir, "joint_pred.log")
                if os.path.isfile(log_p):
                    print("  --- joint_pred.log ---\n" + open(log_p, encoding="utf-8", errors="ignore").read()[-1500:])
                continue
            parsed = _ice_parse_preds_hdf5(out_dir, max_peaks=int(CFG["ICEBERG_MAX_PEAKS"]), debug_dump=(debug_dump and ci == 0))
            n_ok_c = 0
            for sid, key in id_to_key.items():
                if sid in parsed:
                    sim_cache[key] = parsed[sid]
                    n_ok_c += 1
            if n_tot > 20:
                print(f"  [ICEBERG CHUNK {ci+1}/{n_chunks}] Parsed {n_ok_c:,}/{len(sub):,} in {time.time()-t_c:.1f}s (total={len(sim_cache):,}/{n_tot:,})")
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
    if n_tot > 20:
        print(f"[ICEBERG SIM DONE] Parsed {len(sim_cache):,}/{n_tot:,} simulated spectra in {time.time()-t_all:.1f}s!")
    return sim_cache


# ==============================================================================
# [3/5] QUERY SPECTRA LOADER + `--adduct-shift` AUTO-CALIBRATION
# ==============================================================================
def _safe_scalar_float(val, default=float("nan")):
    if val is None: return default
    if isinstance(val, (int, float, np.number)):
        v = float(val)
        return v if math.isfinite(v) else default
    if isinstance(val, (list, tuple, np.ndarray)):
        try:
            arr = np.asarray(val, dtype=np.float64).ravel()
            arr = arr[np.isfinite(arr)]
            return float(arr.mean()) if arr.size > 0 else default
        except Exception:
            return default
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except Exception:
        m = re.search(r"[-+]?\d*\.?\d+", str(val))
        return float(m.group(0)) if m else default


def load_query_specs_for_iceberg(train_pq_path, target_iks, supp_ions, supp_insts):
    t0 = time.time()
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(train_pq_path)
    avail = set(pf.schema_arrow.names)
    ik_c  = next(c for c in ("inchikey14", "ik14", "inchikey") if c in avail)
    mz_c  = next(c for c in ("ms2_mzs", "mzs", "peaks_mz") if c in avail)
    in_c  = next(c for c in ("ms2_normalized_intensities", "ms2_intensities", "intensities") if c in avail)
    cols  = [c for c in (ik_c, mz_c, in_c, "precursor_mz", "adduct", "collision_energy_ev", "collision_energy_orig", "instrument_type") if c in avail]
    target_set = set(target_iks)
    ik_specs = defaultdict(list)

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        ik_s = df[ik_c].astype(str).str.slice(0, 14)
        mask = ik_s.isin(target_set)
        if not mask.any(): continue
        sub = df.loc[mask].copy()
        sub["ik14_clean"] = ik_s.loc[mask].values
        for r in sub.itertuples(index=False):
            ion = _norm_ice_adduct(getattr(r, "adduct", ""), supp_ions)
            if ion is None: continue
            rmz = _safe_scalar_float(getattr(r, "precursor_mz", 0.0), default=0.0)
            if not math.isfinite(rmz) or rmz <= 10.0: continue
            km, ki = _gl_clean_and_centroid(getattr(r, mz_c), getattr(r, in_c), max_peaks=int(CFG["ICEBERG_MAX_PEAKS"]))
            if km.size < 2: continue
            ev = _safe_scalar_float(getattr(r, "collision_energy_ev", None), default=float("nan"))
            if not math.isfinite(ev) or ev <= 0.0:
                ev = _safe_scalar_float(getattr(r, "collision_energy_orig", None), default=30.0)
            ev = float(np.clip(ev if (math.isfinite(ev) and ev > 0.0) else 30.0, 5.0, 120.0))
            ce_bin = float(round(ev / 5.0) * 5.0)
            inst   = _norm_ice_inst(getattr(r, "instrument_type", ""), supp_insts)
            ik_specs[r.ik14_clean].append({
                "mz": km, "int": ki, "raw_mz": rmz, "adduct": ion, "ce_bin": ce_bin, "inst": inst,
            })

    def _pick(sp_list, k_max):
        if len(sp_list) <= k_max:
            return sp_list
        # Prioritize `[M+H]+` first, then diverse CE / adduct
        sp_s = sorted(sp_list, key=lambda x: (0 if x["adduct"] == "[M+H]+" else 1, abs(x["ce_bin"] - 30.0)))
        ch_i = [0]; rem_i = list(range(1, len(sp_s)))
        while len(ch_i) < k_max and rem_i:
            bi = max(rem_i, key=lambda idx: min(abs(sp_s[idx]["ce_bin"] - sp_s[c]["ce_bin"]) + (25.0 if sp_s[idx]["adduct"] != sp_s[c]["adduct"] else 0.0) for c in ch_i))
            ch_i.append(bi); rem_i.remove(bi)
        return [sp_s[i] for i in ch_i]

    k_m = int(CFG["ICEBERG_MAX_Q_SPECS"])
    ik_multi = {ik: _pick(v, k_m) for ik, v in ik_specs.items()}
    ik_1sp   = {ik: _pick(v, 1)   for ik, v in ik_specs.items()}
    print(f"[ICEBERG QUERY SPECTRA LOADED in {time.time()-t0:.1f}s] Supported Mols={len(ik_multi):,}/{len(target_set):,} ({100*len(ik_multi)/max(len(target_set),1):.1f}%)")
    return ik_multi, ik_1sp


def autocalib_adduct_shift(df_val, ik_multi, pred_script, gen_ckpt, int_ckpt, cli_flags, device):
    """
    Tests `--adduct-shift` (False vs True) on real VAL `[M+H]+` ground-truth spectra AND probes
    per-adduct accuracy (`[M+H]+`, `[M+Na]+`, `[M-H]-`, `[M+NH4]+`) so untrained adducts
    (e.g. negative mode on MassSpecGym positive-only models) are cleanly filtered out!
    """
    gt_rows = df_val[df_val["is_true"] == 1].drop_duplicates("mol_pos")
    mh_triples, mh_pairs = [], []
    by_add = defaultdict(list)
    for r in gt_rows.itertuples(index=False):
        tik = str(r.true_ik14)[:14]
        smi = str(r.can_smi)
        if not smi: continue
        for q in ik_multi.get(tik, []):
            ion = q["adduct"]
            key = (smi, ion, q["ce_bin"], q["inst"])
            trip = (smi, tik, ion, q["ce_bin"], q["inst"], q["raw_mz"])
            if ion == "[M+H]+" and len(mh_pairs) < 12:
                mh_triples.append(trip); mh_pairs.append((key, q))
            if ion in ("[M+H]+", "[M+Na]+", "[M-H]-", "[M+NH4]+", "[M+H-H2O]+", "[M+K]+") and len(by_add[ion]) < 6:
                by_add[ion].append((trip, key, q))
    if not mh_pairs:
        return True, "0", {"[M+H]+", "[M+Na]+"}

    best_flag, best_perm, best_sc = True, "0", -1.0
    for p_inv in ("0",):
        for flag in (False, True):
            sc_cache = run_iceberg_batch(mh_triples, pred_script, gen_ckpt, int_ckpt, cli_flags, device, adduct_shift=flag, perm_inv=p_inv, debug_dump=(flag is False))
            vals = []
            for idx_p, (key, q) in enumerate(mh_pairs):
                sp = sc_cache.get(key)
                if sp is None or len(sp[0]) == 0: continue
                em, cm, cr, _ = _gl_compare_obs_vs_sim(q["mz"], q["int"], sp[0], sp[1], q["raw_mz"], tol_da=CFG["PEAK_TOL_DA"], mask_da=CFG["PRECURSOR_MASK_DA"])
                vals.append(0.55 * em + 0.35 * cm + 0.10 * cr)
                if idx_p < 3:
                    print(f"    [SAMPLE-{idx_p} | shift={flag}] raw_mz={q['raw_mz']:.4f} | obs_mz[:5]={np.round(q['mz'][:5],3)} | sim_mz[:5]={np.round(sp[0][:5],3)} | sim_max={float(sp[0].max()):.2f} | ent={em:.3f} cos={cm:.3f}")
            mean_v = float(np.mean(vals)) if vals else 0.0
            print(f"  [ICEBERG AUTO-CALIB] perm_inv={p_inv} adduct_shift={str(flag):<5} -> Matched={len(vals)}/{len(mh_pairs)} | MeanCombSim={mean_v:.4f}")
            if mean_v > best_sc:
                best_sc = mean_v
                best_flag = flag
                best_perm = p_inv
    print(f"  [ICEBERG LOCKED FLAGS] perm_inv={best_perm} | adduct_shift={best_flag} (Best [M+H]+ MeanCombSim={best_sc:.4f}) [OK]")
    if best_sc < 0.15:
        # Print exact `dgl_modules.py`, `joint_model.py`, & `dgl_graph_ops.py` lines for instant diagnosis!
        repo_r = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(pred_script))))
        for rel_f, l0, l1 in [
            ("src/ms_pred/nn_utils/dgl_modules.py", 100, 220),
            ("src/ms_pred/iceberg/joint_model.py", 160, 245),
            ("src/ms_pred/nn_utils/dgl_graph_ops.py", 220, 340),
        ]:
            fp_d = os.path.join(repo_r, rel_f)
            if os.path.isfile(fp_d):
                print(f"\n  === SOURCE DUMP: {rel_f} [{l0}:{l1}] ===")
                for li, ln in enumerate(open(fp_d, encoding="utf-8", errors="ignore").read().splitlines()[l0-1:l1], l0):
                    print(f"    L{li:3d}: {ln[:130]}")
    assert best_sc >= 0.15, f"ICEBERG auto-calibration similarity too low ({best_sc:.4f}) — inspect source dump above!"

    # Probe each supported adduct separately (never mix unsupported adducts in one TSV!)
    active_ions = {"[M+H]+"}
    for ion, lst in sorted(by_add.items()):
        if ion not in ("[M+H]+", "[M+Na]+"):
            continue
        p_cache = run_iceberg_batch([t for t, _, _ in lst], pred_script, gen_ckpt, int_ckpt, cli_flags, device, adduct_shift=best_flag, perm_inv=best_perm)
        vals = []
        for _, key, q in lst:
            sp = p_cache.get(key)
            if sp is None or len(sp[0]) == 0: continue
            em, cm, cr, _ = _gl_compare_obs_vs_sim(q["mz"], q["int"], sp[0], sp[1], q["raw_mz"], tol_da=CFG["PEAK_TOL_DA"], mask_da=CFG["PRECURSOR_MASK_DA"])
            vals.append(0.55 * em + 0.35 * cm + 0.10 * cr)
        mv = float(np.mean(vals)) if vals else 0.0
        keep = (mv >= 0.18) or (ion == "[M+H]+")
        if keep:
            active_ions.add(ion)
        print(f"  [ICEBERG ADDUCT AUDIT] {ion:12s} -> Matched={len(vals)}/{len(lst)} | MeanCombSim={mv:.4f} | Keep={keep}")
    print(f"  [ICEBERG ACTIVE ADDUCTS] {sorted(active_ions)}")
    return best_flag, best_perm, active_ions


# ==============================================================================
# [4/5] 9-SCORER MONOTONIC FEATURE SPEC, DUAL-RANKER, CONSENSUS, & EVALUATION
# ==============================================================================
def eval_ranking(df, scores, n_total_mols):
    tmp = pd.DataFrame({"m": df["mol_pos"].to_numpy(), "t": df["is_true"].to_numpy(), "s": np.asarray(scores, dtype=np.float64)})
    tmp.sort_values(["m", "s"], ascending=[True, False], kind="mergesort", inplace=True)
    tmp["rk"] = tmp.groupby("m", sort=False).cumcount() + 1
    hits = tmp[tmp["t"] == 1]
    if len(hits) == 0:
        return {"Pool%": 0.0, "Top-25%": 0.0, "Top-5%": 0.0, "Top-1%": 0.0, "MRR@25": 0.0}
    best_rk = hits.groupby("m")["rk"].min().to_numpy(dtype=np.float64)
    n_d = float(max(n_total_mols, 1))
    mrr25 = float(np.sum(np.where(best_rk <= 25.0, 1.0 / best_rk, 0.0))) / n_d
    return {
        "Pool%":   round(100.0 * len(best_rk) / n_d, 2),
        "Top-25%": round(100.0 * float(np.sum(best_rk <= 25.0)) / n_d, 2),
        "Top-5%":  round(100.0 * float(np.sum(best_rk <= 5.0))  / n_d, 2),
        "Top-1%":  round(100.0 * float(np.sum(best_rk <= 1.0))  / n_d, 2),
        "MRR@25":  round(mrr25, 4),
    }


def _within_mol_z(vals, mol_pos_arr):
    out = np.zeros(len(vals), dtype=np.float64)
    df_t = pd.DataFrame({"m": mol_pos_arr, "v": vals})
    for _, idx in df_t.groupby("m", sort=False).groups.items():
        ia = np.asarray(idx, dtype=np.int64)
        v = vals[ia].astype(np.float64)
        sd = float(v.std())
        out[ia] = np.clip((v - float(v.mean())) / (sd if sd > 1e-6 else 1.0), -4.0, 4.0)
    return out


def get_m9b_feature_spec():
    """
    57 strictly monotonic, 100% trap-free features across 8 clean orthogonal channels (`ICE + GL` Triple-Fwd Stack):
      NOTE: Intentionally EXCLUDES self-masked `an12_iso_*` (forensic M9A finding: self-`ik14` masking
      penalizes true molecules present in `train.parquet` relative to close decoys, costing -63 Top-64 hits!).
      Uses ONLY clean, symmetric Shifted `Analog N12` (`|dM| > 0.030 Da`, proven +0.083 LB in M8!).
    """
    return [
        # Channel 1: M2 Spectral + Bio + DeNovo Core (20)
        ("in_ret", +1), ("zone_a", +1), ("is_curated", +1), ("cur_count", +1),
        ("b_coconut", +1), ("log_pmid", +1), ("in_denovo", +1), ("is_both", +1),
        ("w_votes", +1), ("log_p_ens", +1), ("rrf_w", +1),
        ("fp_bll_unc_gap", +1), ("fp_bll_unc_z", +1), ("fp_bll_solo_gap", +1),
        ("fp_bll_smi_gap", +1), ("bll_r3_gap", +1), ("bll_path_gap", +1),
        ("fp_cos_w_gap", +1), ("ac_l1_12_gap", -1), ("cauchy_pen_gap", -1),
        # Channel 2: 2-Way SMILES TF (4)
        ("tf_z_w", +1), ("tf_z_min", +1), ("tf_gap_w", +1), ("tf_lse_w", +1),
        # Channel 3: GLACIER Forward MS/MS (5)
        ("gl_ent_m", +1), ("gl_cos_m", +1), ("gl_comb_gap", +1), ("gl_comb_z", +1), ("gl_ent_gap", +1),
        # Channel 4: In-Domain All-Adduct CASMI-FwdSpec-M7 (3)
        ("m7_comb", +1), ("m7_comb_gap", +1), ("m7_comb_z", +1),
        # Channel 5: Clean Symmetric Shifted Analog N12 (|dM| > 0.030 Da, 7 feats — 0% self-mask decoy trap!)
        ("an12_max_wsim", +1), ("an12_top3_wsim", +1), ("an12_top12_wsim", +1),
        ("an12_max_tan", +1), ("an12_exact_bio", +1), ("an12_wsim_gap", +1), ("an12_wsim_z", +1),
        # Channel 6: MetFrag-Lite (5)
        ("mf_int_expl", +1), ("mf_w_score", +1), ("mf_n_expl", +1), ("mf_w_gap", +1), ("mf_w_z", +1),
        # Channel 7: CASMI-IsoBiEnc-v2 (5)
        ("bienc_cos", +1), ("bienc_fp_bll", +1), ("bienc_cos_gap", +1), ("bienc_cos_z", +1), ("bienc_fp_gap", +1),
        # Channel 8: NEW Official `ICEBERG 2.1` + `ICE+GL` Dual-Simulator Synergy (8)
        ("ice_ent_m", +1), ("ice_cos_m", +1), ("ice_comb", +1), ("ice_ent_gap", +1),
        ("ice_comb_gap", +1), ("ice_comb_z", +1), ("ice_gl_min_z", +1), ("ice_gl_mean", +1),
    ]


def fit_dual_rankers_5fold(df_val):
    spec  = get_m9b_feature_spec()
    fcols = [c for c, _ in spec if c in df_val.columns]
    signs = [s for c, s in spec if c in df_val.columns]
    Xv = np.nan_to_num(df_val[fcols].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    yv = df_val["is_true"].to_numpy(np.int32)
    gv = df_val["mol_pos"].to_numpy(np.int32)

    def _prep_pos(X, y, g):
        pm = set(g[y == 1].tolist())
        kp = np.array([gi in pm for gi in g], dtype=bool)
        Xf, yf, gf = X[kp], y[kp], g[kp]
        od = np.argsort(gf, kind="mergesort")
        Xf, yf, gf = Xf[od], yf[od], gf[od]
        _, cnts = np.unique(gf, return_counts=True)
        return Xf, yf, gf, cnts

    def _fit_lgb(Xtr, ytr, gtr):
        Xf, yf, _, cnts = _prep_pos(Xtr, ytr, gtr)
        rk = lgb.LGBMRanker(
            objective="lambdarank", lambdarank_truncation_level=25,
            n_estimators=220, learning_rate=0.032, num_leaves=7, max_depth=3,
            min_child_samples=38, subsample=0.8, colsample_bytree=0.70, reg_lambda=8.5,
            monotone_constraints=signs, random_state=CFG["SEED"], verbose=-1, n_jobs=CFG["CPU_WORKERS"],
        )
        rk.fit(Xf, yf, group=cnts)
        return rk

    def _fit_ranker2(Xtr, ytr, gtr):
        Xf, yf, gf, cnts = _prep_pos(Xtr, ytr, gtr)
        if _HAS_CAT:
            try:
                tr_pool = CatPool(data=Xf, label=yf.astype(np.float32), group_id=gf.astype(np.int64))
                cb = CatBoostRanker(
                    loss_function="YetiRank", iterations=440, learning_rate=0.04, depth=4,
                    l2_leaf_reg=12.0, random_seed=CFG["SEED"], verbose=0, thread_count=CFG["CPU_WORKERS"],
                )
                cb.fit(tr_pool)
                return ("catboost", cb)
            except Exception as e_cb:
                print(f"  [CATBOOST WARN] {e_cb} -> fallback LGBM-XENDCG")
        rk2 = lgb.LGBMRanker(
            objective="rank_xendcg", n_estimators=260, learning_rate=0.03, num_leaves=5, max_depth=2,
            min_child_samples=45, subsample=0.75, colsample_bytree=0.55, extra_trees=True, reg_lambda=12.0,
            monotone_constraints=signs, random_state=CFG["SEED"] + 7, verbose=-1, n_jobs=CFG["CPU_WORKERS"],
        )
        rk2.fit(Xf, yf, group=cnts)
        return ("lgb_xendcg", rk2)

    um = np.unique(gv)
    kf = KFold(n_splits=CFG["N_FOLDS"], shuffle=True, random_state=CFG["SEED"])
    oof_lgb = np.zeros(len(df_val), dtype=np.float64)
    oof_r2  = np.zeros(len(df_val), dtype=np.float64)
    r2_kind = "catboost" if _HAS_CAT else "lgb_xendcg"

    for tr_i, _ in kf.split(um):
        trs = set(um[tr_i].tolist())
        tm = np.array([g in trs for g in gv], dtype=bool)
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(Xv[tm]); Xva_s = sc.transform(Xv[~tm])
        oof_lgb[~tm] = _fit_lgb(Xtr_s, yv[tm], gv[tm]).predict(Xva_s)
        r2_kind, rk2 = _fit_ranker2(Xtr_s, yv[tm], gv[tm])
        oof_r2[~tm]  = rk2.predict(Xva_s)

    sc_full = StandardScaler()
    Xv_s = sc_full.fit_transform(Xv)
    rk1_full = _fit_lgb(Xv_s, yv, gv)
    r2_kind, rk2_full = _fit_ranker2(Xv_s, yv, gv)

    gains = rk1_full.booster_.feature_importance(importance_type="gain")
    tot_g = float(gains.sum()) + 1e-12
    fam_g = {
        "ICEBERG_2.1": sum(100.0 * g / tot_g for fn, g in zip(fcols, gains) if fn.startswith("ice_")),
        "GLACIER":     sum(100.0 * g / tot_g for fn, g in zip(fcols, gains) if fn.startswith("gl_")),
        "FwdSpec_M7":  sum(100.0 * g / tot_g for fn, g in zip(fcols, gains) if fn.startswith("m7_")),
        "Analog_N12+": sum(100.0 * g / tot_g for fn, g in zip(fcols, gains) if fn.startswith("an12_")),
        "2Way_TF":     sum(100.0 * g / tot_g for fn, g in zip(fcols, gains) if fn.startswith("tf_")),
        "IsoBiEnc_v2": sum(100.0 * g / tot_g for fn, g in zip(fcols, gains) if fn.startswith("bienc_")),
        "MetFrag":     sum(100.0 * g / tot_g for fn, g in zip(fcols, gains) if fn.startswith("mf_")),
    }
    print(f"\n[M9B 9-SCORER DUAL-RANKER TRAINED] Feats={len(fcols)} | Ranker1=MonotonicLGB | Ranker2={r2_kind}")
    print(f"  Channel Gain Breakdown: { {k: f'{v:.1f}%' for k, v in fam_g.items()} }")
    for i in np.argsort(-gains)[:15]:
        print(f"    {fcols[i]:22s}: {100.0*gains[i]/tot_g:5.1f}%")

    return {
        "feat_cols": fcols, "signs": signs, "scaler": sc_full,
        "lgb": rk1_full, "r2_kind": r2_kind, "ranker2": rk2_full,
        "oof_lgb": oof_lgb, "oof_r2": oof_r2,
    }


def predict_dual(pack, df):
    X = np.nan_to_num(df[pack["feat_cols"]].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    Xs = pack["scaler"].transform(X)
    return pack["lgb"].predict(Xs).astype(np.float64), pack["ranker2"].predict(Xs).astype(np.float64)


def compute_rank_stability_consensus(df, ch_map, ch_weights, rrf_k=12.0, alpha_z=0.68):
    out = np.zeros(len(df), dtype=np.float64)
    for _, idx in df.groupby("mol_pos", sort=False).groups.items():
        ia = np.asarray(idx, dtype=np.int64)
        K = len(ia)
        z_acc = np.zeros(K, np.float64); r_acc = np.zeros(K, np.float64); w_sum = 0.0
        for cname, w in ch_weights.items():
            if w <= 0.0 or cname not in ch_map: continue
            vals = ch_map[cname][ia]
            sd = float(vals.std())
            if sd < 1e-6: continue
            zv = np.clip((vals - float(vals.mean())) / sd, -3.5, 3.5)
            od = np.argsort(-vals)
            rk = np.empty(K, np.float64); rk[od] = np.arange(1, K + 1, dtype=np.float64)
            rv = 1.0 / (rrf_k + rk)
            rz = (rv - float(rv.mean())) / (float(rv.std()) + 1e-6)
            z_acc += w * zv; r_acc += w * rz; w_sum += w
        if w_sum > 0.0:
            out[ia] = alpha_z * (z_acc / w_sum) + (1.0 - alpha_z) * (r_acc / w_sum)
    return out


def apply_guarded_rank1_lock(df, anchor_scores, fusion_scores, lock_margin=0.60, override_gain=0.90):
    out = np.asarray(fusion_scores, dtype=np.float64).copy()
    n_locked = 0; n_swapped = 0
    for _, idx in df.groupby("mol_pos", sort=False).groups.items():
        ia = np.asarray(idx, dtype=np.int64)
        if len(ia) < 2: continue
        a = anchor_scores[ia]; f = fusion_scores[ia]
        a_ord = np.argsort(-a)
        a1, a2 = int(a_ord[0]), int(a_ord[1])
        f_top  = int(np.argmax(f))
        if f_top == a1: continue
        a_marg = (a[a1] - a[a2]) / (float(a.std()) + 1e-6)
        f_gain = (f[f_top] - f[a1]) / (float(f.std()) + 1e-6)
        if a_marg >= lock_margin and f_gain < override_gain:
            out[ia[a1]] = float(f.max()) + 0.05
            n_locked += 1
        else:
            n_swapped += 1
    return out, n_locked, n_swapped


# ==============================================================================
# [5/5] MAIN ORCHESTRATOR
# ==============================================================================
def main():
    t_all = time.time()
    seed_everything(CFG["SEED"])
    os.makedirs(CFG["OUT_DIR"], exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 108)
    print(f"[MILESTONE 9B — OFFICIAL ICEBERG 2.1 + 9-SCORER DUAL-RANKER (`ICE + GL` STACK)] Device={device} | CatBoost={_HAS_CAT}")
    print("=" * 108)

    # 1. Load cached Milestone 9A 8-channel Top-32 tables (`0.5s` — zero recomputation!)
    m9a_dfs = {}
    for sp in CFG["SPLITS"]:
        p = find_file_walk([], f"m9a_top32_{sp}.parquet")
        assert p, f"Missing `m9a_top32_{sp}.parquet`! Attach your completed Milestone 9A notebook output."
        m9a_dfs[sp] = pd.read_parquet(p)
        print(f"  [LOADED M9A CACHE | {sp:<8}] {p} ({len(m9a_dfs[sp]):,} rows, {len(m9a_dfs[sp].columns)} cols)")

    m9a_pkl = find_file_walk([], "reranker_hybrid_path2_m9a_8scorer.pkl")
    m9a_ref = pickle.load(open(m9a_pkl, "rb")) if (m9a_pkl and os.path.isfile(m9a_pkl)) else None

    train_pq = find_file_walk([CFG["TRAIN_PARQUET_PATH"]], "train.parquet")
    assert train_pq, "Missing train.parquet!"

    # 2. Setup Offline `ICEBERG 2.1` Environment
    repo_dir, gen_ckpt, int_ckpt, pred_script, cli_flags, supp_ions, supp_insts = setup_iceberg_offline_env()

    # 3. Load supported-adduct query spectra for all 1,273 target VAL/NP molecules
    all_target_iks = sorted({str(x)[:14] for df_s in m9a_dfs.values() for x in df_s["true_ik14"].unique().tolist()})
    ik_multi, ik_1sp = load_query_specs_for_iceberg(train_pq, all_target_iks, supp_ions, supp_insts)

    # 4. Auto-calibrate `--adduct-shift`, `perm_inv`, & active trained adducts on real VAL spectra (~20s!)
    best_adduct_shift, best_perm_inv, active_ions = autocalib_adduct_shift(m9a_dfs["VAL"], ik_multi, pred_script, gen_ckpt, int_ckpt, cli_flags, device)
    ik_multi = {ik: [q for q in ql if q["adduct"] in active_ions] for ik, ql in ik_multi.items()}
    ik_multi = {ik: ql for ik, ql in ik_multi.items() if ql}
    ik_1sp   = {ik: [q for q in ql if q["adduct"] in active_ions] for ik, ql in ik_1sp.items()}
    ik_1sp   = {ik: ql for ik, ql in ik_1sp.items() if ql}
    supp_ions = active_ions

    # 5. Collect ALL unique `(SMILES, ik14, Adduct, CE_bin, Inst, prec_mz)` across VAL + NP-1SPEC + NP-XPOL ONCE!
    uniq_map = {}
    for sp, df_s in m9a_dfs.items():
        qmap = ik_1sp if sp == "NP-1SPEC" else ik_multi
        ik_col = "ik14" if "ik14" in df_s.columns else "cand_ik14"
        for m_pos, g_idx in df_s.groupby("mol_pos", sort=False).groups.items():
            ia = np.asarray(g_idx, dtype=np.int64)
            tik = str(df_s.loc[ia[0], "true_ik14"])[:14]
            ql = qmap.get(tik)
            if not ql: continue
            smis = df_s.loc[ia, "can_smi"].astype(str).tolist()
            iks  = df_s.loc[ia, ik_col].astype(str).str.slice(0, 14).tolist() if ik_col in df_s.columns else [""] * len(ia)
            for q in ql:
                for smi, cik in zip(smis, iks):
                    if not smi: continue
                    key = (smi, q["adduct"], q["ce_bin"], q["inst"])
                    if key not in uniq_map:
                        uniq_map[key] = (smi, cik, q["adduct"], q["ce_bin"], q["inst"], q["raw_mz"])

    triples_list = sorted(uniq_map.values())
    print(f"\n[ICEBERG WORKLOAD] Total unique (SMILES, Adduct, CE, Inst) triples across ALL 3 splits = {len(triples_list):,}")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    sim_cache = run_iceberg_batch(triples_list, pred_script, gen_ckpt, int_ckpt, cli_flags, device, adduct_shift=best_adduct_shift, perm_inv=best_perm_inv)

    # 6. Score `ICEBERG 2.1` + `ICE+GL` synergy features on all 3 splits & save cached parquets!
    m9b_dfs = {}
    n_mols_map = {"VAL": 1024, "NP-1SPEC": 250, "NP-XPOL": 250}
    tol_da  = float(CFG["PEAK_TOL_DA"])
    mask_da = float(CFG["PRECURSOR_MASK_DA"])

    for sp in CFG["SPLITS"]:
        df = m9a_dfs[sp].copy().reset_index(drop=True)
        qmap = ik_1sp if sp == "NP-1SPEC" else ik_multi
        Nr = len(df)
        ice_ent = np.zeros(Nr, np.float32); ice_cos = np.zeros(Nr, np.float32); ice_cmb = np.zeros(Nr, np.float32)
        ice_eg  = np.full(Nr, -1.0, np.float32); ice_cg = np.full(Nr, -1.0, np.float32); ice_cz = np.zeros(Nr, np.float32)
        has_ice = np.zeros(Nr, np.float32)

        for _, g_idx in df.groupby("mol_pos", sort=False).groups.items():
            ia = np.asarray(g_idx, dtype=np.int64)
            tik = str(df.loc[ia[0], "true_ik14"])[:14]
            ql = qmap.get(tik)
            if not ql: continue
            smis = df.loc[ia, "can_smi"].astype(str).tolist()
            K = len(ia)
            le = np.zeros(K, np.float64); lc = np.zeros(K, np.float64); lb = np.zeros(K, np.float64); lh = np.zeros(K, np.int8)
            for j, smi in enumerate(smis):
                es, cs, rs = [], [], []
                for q in ql:
                    sp_s = sim_cache.get((smi, q["adduct"], q["ce_bin"], q["inst"]))
                    if sp_s is None or len(sp_s[0]) == 0: continue
                    em, cm, cr, _ = _gl_compare_obs_vs_sim(q["mz"], q["int"], sp_s[0], sp_s[1], q["raw_mz"], tol_da=tol_da, mask_da=mask_da)
                    es.append(em); cs.append(cm); rs.append(cr)
                if es:
                    em_m, cm_m, cr_m = float(np.mean(es)), float(np.mean(cs)), float(np.mean(rs))
                    le[j] = em_m; lc[j] = cm_m; lb[j] = 0.55 * em_m + 0.35 * cm_m + 0.10 * cr_m; lh[j] = 1
            if lh.sum() >= 2 and float(lb.std()) > 1e-6:
                ice_ent[ia] = le.astype(np.float32); ice_cos[ia] = lc.astype(np.float32); ice_cmb[ia] = lb.astype(np.float32)
                has_ice[ia] = lh.astype(np.float32)
                ice_eg[ia]  = (le - float(le.max())).astype(np.float32)
                ice_cg[ia]  = (lb - float(lb.max())).astype(np.float32)
                ice_cz[ia]  = np.clip((lb - float(lb.mean())) / float(lb.std()), -4.0, 4.0).astype(np.float32)

        has_gl = df["has_glacier"].to_numpy(np.float32)
        gl_cmb = df["gl_comb"].to_numpy(np.float32)
        gl_cz  = df["gl_comb_z"].to_numpy(np.float32)
        both_m = (has_ice > 0.5) & (has_gl > 0.5)
        ice_gl_min_z = np.where(both_m, np.minimum(ice_cz, gl_cz), np.where(has_ice > 0.5, ice_cz, gl_cz)).astype(np.float32)
        ice_gl_mean  = np.where(both_m, 0.5 * (ice_cmb + gl_cmb), np.where(has_ice > 0.5, ice_cmb, gl_cmb)).astype(np.float32)

        df["has_iceberg"]  = has_ice
        df["ice_ent_m"]    = ice_ent
        df["ice_cos_m"]    = ice_cos
        df["ice_comb"]     = ice_cmb
        df["ice_ent_gap"]  = ice_eg
        df["ice_comb_gap"] = ice_cg
        df["ice_comb_z"]   = ice_cz
        df["ice_gl_min_z"] = ice_gl_min_z
        df["ice_gl_mean"]  = ice_gl_mean

        m9b_dfs[sp] = df
        out_pq = os.path.join(CFG["OUT_DIR"], f"m9b_top32_{sp}.parquet")
        df.to_parquet(out_pq, index=False)
        cov_r = df[df["has_iceberg"] > 0.5]
        print(
            f"  [ICEBERG READY | {sp:<8}] Cov={100*has_ice.mean():.1f}% | "
            f"Mean(IceEnt={cov_r['ice_ent_m'].mean() if len(cov_r) else 0:.3f}, IceCos={cov_r['ice_cos_m'].mean() if len(cov_r) else 0:.3f}) -> {out_pq}"
        )

    # 7. Fit 5-Fold Trap-Free 8-Channel `ICE+GL` Dual-Ranker (`Monotonic LGB` + `CatBoost YetiRank`) strictly on `VAL`!
    dual_pack = fit_dual_rankers_5fold(m9b_dfs["VAL"])
    cons_w = {"m2": 0.34, "ice": 0.16, "gl": 0.14, "m7": 0.10, "an12": 0.12, "bienc": 0.06, "mf": 0.03, "tf": 0.05}

    def _get_scores(sp, df_s):
        m2_s = df_s["m2_lgb_sc"].to_numpy(np.float64)
        an12_c = 0.55 * df_s["an12_top3_wsim"].to_numpy(np.float64) + 0.45 * df_s["an12_max_wsim"].to_numpy(np.float64)
        ch_map = {
            "m2":    m2_s,
            "ice":   np.where(df_s["has_iceberg"].to_numpy() > 0.5, df_s["ice_comb"].to_numpy(np.float64), 0.0),
            "gl":    np.where(df_s["has_glacier"].to_numpy() > 0.5, df_s["gl_comb"].to_numpy(np.float64), 0.0),
            "m7":    np.where(df_s["has_m7"].to_numpy() > 0.5, df_s["m7_comb"].to_numpy(np.float64), 0.0),
            "an12":  np.where(df_s["has_an12"].to_numpy() > 0.5, an12_c, 0.0),
            "bienc": np.where(df_s["has_bienc"].to_numpy() > 0.5, df_s["bienc_cos"].to_numpy(np.float64), 0.0),
            "mf":    df_s["mf_w_score"].to_numpy(np.float64),
            "tf":    df_s["tf_z_w"].to_numpy(np.float64),
        }
        if sp == "VAL":
            lgb_s, r2_s = dual_pack["oof_lgb"], dual_pack["oof_r2"]
        else:
            lgb_s, r2_s = predict_dual(dual_pack, df_s)
        cons_s = compute_rank_stability_consensus(df_s, ch_map, cons_w, rrf_k=CFG["RRF_K_CONSENSUS"], alpha_z=0.68)
        mp_a = df_s["mol_pos"].to_numpy(np.int32)
        return m2_s, ch_map, _within_mol_z(lgb_s, mp_a), _within_mol_z(r2_s, mp_a), _within_mol_z(cons_s, mp_a)

    # Calibrate blend & Rank-1 Lock strictly on VAL OOF!
    _, _, val_lgb, val_r2, val_cons = _get_scores("VAL", m9b_dfs["VAL"])
    best_blend = {"w_lgb": 0.60, "w_r2": 0.25, "w_cons": 0.15}
    best_val_b = -1.0
    for wl in (0.45, 0.55, 0.60, 0.70):
        for wr in (0.15, 0.25, 0.35):
            wc = round(1.0 - wl - wr, 2)
            if wc < 0.05 or wc > 0.35: continue
            mv = eval_ranking(m9b_dfs["VAL"], wl * val_lgb + wr * val_r2 + wc * val_cons, n_mols_map["VAL"])["MRR@25"]
            if mv > best_val_b:
                best_val_b = mv
                best_blend = {"w_lgb": wl, "w_r2": wr, "w_cons": wc}
    print(f"\n[CALIBRATED M9B BLEND ON VAL OOF] {best_blend} -> VAL MRR@25={best_val_b:.4f}")

    val_fus = best_blend["w_lgb"] * val_lgb + best_blend["w_r2"] * val_r2 + best_blend["w_cons"] * val_cons
    val_anc = 0.75 * val_lgb + 0.25 * val_cons
    best_lock = {"lock_margin": 0.60, "override_gain": 0.90}
    best_val_l = best_val_b
    for lm in (0.35, 0.55, 0.75, 1.00):
        for og in (0.65, 0.85, 1.10):
            sc_l, _, _ = apply_guarded_rank1_lock(m9b_dfs["VAL"], val_anc, val_fus, lock_margin=lm, override_gain=og)
            mv = eval_ranking(m9b_dfs["VAL"], sc_l, n_mols_map["VAL"])["MRR@25"]
            if mv > best_val_l:
                best_val_l = mv
                best_lock = {"lock_margin": lm, "override_gain": og}
    print(f"[CALIBRATED RANK-1 LOCK ON VAL OOF] {best_lock} -> VAL MRR@25={best_val_l:.4f}")

    # 8. FULL 9-SCORER SHOWDOWN ACROSS VAL, NP-1SPEC, NP-XPOL!
    summary = {}
    for sp in CFG["SPLITS"]:
        df_s = m9b_dfs[sp]
        N = n_mols_map[sp]
        m2_s, ch_map, lgb_z, r2_z, cons_z = _get_scores(sp, df_s)
        mp_a = df_s["mol_pos"].to_numpy(np.int32)
        m2_z = _within_mol_z(m2_s, mp_a)
        m4_s = np.where(df_s["has_glacier"].to_numpy() > 0.5, 0.70 * m2_z + 0.30 * df_s["gl_comb_z"].to_numpy(np.float64), m2_z)
        ice_gl_pure = df_s["ice_gl_mean"].to_numpy(np.float64)
        dual_z = 0.65 * lgb_z + 0.35 * r2_z
        fus_s  = best_blend["w_lgb"] * lgb_z + best_blend["w_r2"] * r2_z + best_blend["w_cons"] * cons_z
        lck_s, nl, ns = apply_guarded_rank1_lock(df_s, 0.75 * lgb_z + 0.25 * cons_z, fus_s, lock_margin=best_lock["lock_margin"], override_gain=best_lock["override_gain"])

        rows = [
            {"Model": "0. M2 Baseline (0.248 LB)",                        **eval_ranking(df_s, m2_s,           N)},
            {"Model": "1. Pure GLACIER Only (0% Meta)",                   **eval_ranking(df_s, ch_map["gl"],   N)},
            {"Model": "2. Pure ICEBERG 2.1 Only (0% Meta) ★",             **eval_ranking(df_s, ch_map["ice"],  N)},
            {"Model": "3. Pure Dual-Sim ICE+GL Only (0% Meta) ★",         **eval_ranking(df_s, ice_gl_pure,    N)},
            {"Model": "4. M4 Anchor (M2 + GLACIER 70/30 -> 0.288 LB)",    **eval_ranking(df_s, m4_s,           N)},
            {"Model": "5. M9B 9-Scorer Monotonic LGB (63 feats) ★",       **eval_ranking(df_s, lgb_z,          N)},
            {"Model": f"6. M9B Ranker-2 ({dual_pack['r2_kind']}, 63 feats)",**eval_ranking(df_s, r2_z,         N)},
            {"Model": "7. M9B 9-Channel Rank-Stability Consensus",        **eval_ranking(df_s, cons_z,         N)},
            {"Model": "8. M9B Dual-Ranker (65% LGB + 35% R2) ★",          **eval_ranking(df_s, dual_z,         N)},
            {"Model": "9. M9B Full Fusion (LGB + R2 + Consensus) ★",      **eval_ranking(df_s, fus_s,          N)},
            {"Model": "10. M9B Full Fusion + Guarded Rank-1 Lock ★",      **eval_ranking(df_s, lck_s,          N)},
        ]
        summary[sp] = rows
        print(f"\n{'='*108}")
        print(f"[MILESTONE 9B 9-SCORER SHOWDOWN | {sp} (N={N:,}) | Locked={nl}, Swapped={ns}]")
        print(f"{'='*108}")
        print(pd.DataFrame(rows).to_string(index=False))

    # 9. Export Production Milestone 9B 9-Scorer Bundle!
    out_pkl = os.path.join(CFG["OUT_DIR"], "reranker_hybrid_path2_m9b_9scorer.pkl")
    with open(out_pkl, "wb") as f:
        pickle.dump({
            "version":            "path2_m9b_iceberg_9scorer_v1",
            "iceberg_adduct_shift": best_adduct_shift,
            "iceberg_perm_inv":   best_perm_inv,
            "iceberg_supp_ions":  sorted(supp_ions),
            "stage_a2_cfg":       {"mode": "additive_m8_safe", "w_bienc": 0.25, "w_an12_shifted": 0.25},
            "dual_pack":          {k: v for k, v in dual_pack.items() if k not in ("oof_lgb", "oof_r2")},
            "consensus_weights":  cons_w,
            "rrf_k":              CFG["RRF_K_CONSENSUS"],
            "alpha_z":            0.68,
            "blend_weights":      best_blend,
            "rank1_lock_cfg":     best_lock,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(os.path.join(CFG["OUT_DIR"], "m9b_benchmark_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*108}")
    print(f"[MILESTONE 9B COMPLETE in {(time.time()-t_all)/60:.2f} min]")
    print(f"  • 9-Scorer Dual-Ranker Bundle : {out_pkl} ({os.path.getsize(out_pkl)/1e3:.1f} KB)")
    print(f"  • ICEBERG adduct_shift locked : {best_adduct_shift}")
    print("=" * 108)


if __name__ == "__main__":
    main()
