#!/usr/bin/env python3
"""Load every trained component of the final NEW4 submission from this folder and check it.

NEW4 (public LB 0.368, private LB 0.381) is not one network but a pipeline of 9 trained parts. This script builds
each part with the exact classes and loader code of the submission script, so what it loads is what the
submission ran:

  de novo generators   SMI_FWD, SMI_REV (v5.5 SMILES), SF_FWD, SF_REV (v5.7 BPE-SELFIES)
  scorers              CASMI-IsoBiEnc-v2, CASMI-FwdSpec-M7, CASMI-FwdSpec-M11
  rankers              M2 hybrid LightGBM (Stage B1), NEW4 M11B dual-polarity bundle (Stage B1.5)
  indexes              Tier-0 train-spectrum library, Analog-N12 library fingerprints
  third party          GLACIER and ICEBERG checkpoints (only checked here; they run through ms-pred)

Usage (from anywhere):
    python weights/load_new4_components.py                 # load everything on CPU, print a summary
    python weights/load_new4_components.py --device cuda   # same on GPU
    python weights/load_new4_components.py --skip-indexes  # skip the 835 MB Tier-0 index
    python weights/load_new4_components.py --verify        # also check sha256 against _manifest_sha256.json

In your own code:
    from load_new4_components import load_all
    parts = load_all(device="cuda")
    net, tok = parts["denovo"]["SF_FWD"]        # SpectralMCTTransformerV55Universal + its tokenizer
    m11 = parts["scorers"]["fwdspec_m11"]       # CASMIFwdSpecM11
    bundle = parts["rankers"]["new4"]           # dict with global / mh_spec / nonmh_spec heads
    sub = parts["module"]                       # the submission script as a module (all pipeline functions)

Importing the submission script does not start the pipeline: `main()` only runs under `__main__`.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import pickle
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SUB_SCRIPT = os.path.join(ROOT, "submission", "casmi26_submission_path2_m11_testlike_new4.py")
UTILS = os.path.join(ROOT, "utils")

PATHS = {
    "SMI_FWD":       ("denovo/smi_fwd_v5_5/best_v5_5_final_listdpo.pt",            "denovo/smiles_vocab/trained_vocabulary.json"),
    "SMI_REV":       ("denovo/smi_rev_v5_5/best_v5_5_rev_final_listdpo.pt",        "denovo/smiles_vocab/trained_vocabulary.json"),
    "SF_FWD":        ("denovo/sf_fwd_v5_7/best_v5_7_selfies_final_listdpo.pt",     "denovo/sf_fwd_v5_7/selfies_bpe_v5_7_comp1024.json"),
    "SF_REV":        ("denovo/sf_rev_v5_7/best_v5_7_selfies_rev_final_listdpo.pt", "denovo/sf_rev_v5_7/selfies_bpe_v5_7_comp1024_rev.json"),
    "bienc":         "scorers/isomer_biencoder_v2/casmi_isomer_biencoder_v2.pt",
    "fwdspec_m7":    "scorers/fwdspec_m7/casmi_fwdspec_m7.pt",
    "fwdspec_m11":   "scorers/fwdspec_m11/casmi_fwdspec_m11.pt",
    "m2":            "rankers/m2_hybrid/reranker_hybrid_path2_v1.pkl",
    "new4":          "rankers/new4_m11b_10scorer/reranker_hybrid_path2_m11b_10scorer_dualpol.pkl",
    "tier0":         "indexes/tier0/tier0_train_spectral_index.npz",
    "m8_analog":     "indexes/m8_analog/m8_analog_lib_fps.npz",
    "glacier":       "scorers/glacier/best.ckpt",
    "iceberg_gen":   "scorers/iceberg/iceberg_gen.ckpt",
    "iceberg_inten": "scorers/iceberg/iceberg_inten.ckpt",
}


def w(rel):
    return os.path.join(HERE, rel)


def import_submission():
    """Import the submission script as a module, with the two utility scripts on the path."""
    if UTILS not in sys.path:
        sys.path.insert(0, UTILS)
    spec = importlib.util.spec_from_file_location("new4_submission", SUB_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def n_params(net):
    return sum(p.numel() for p in net.parameters())


def load_all(device="cpu", skip_indexes=False):
    import numpy as np
    import torch

    t0 = time.time()
    sub = import_submission()
    dev = torch.device(device)
    out = {"module": sub, "denovo": {}, "scorers": {}, "rankers": {}, "indexes": {}}

    # 1) De novo generators: the submission's own auto-introspecting loader, pointed at the local files
    for name in ("SMI_FWD", "SMI_REV", "SF_FWD", "SF_REV"):
        ckpt, vocab = PATHS[name]
        spec = dict(sub.MODEL_SPECS[name], ckpt_path=w(ckpt), vocab_path=w(vocab))
        sub.MODEL_SPECS[name] = spec
        net, tok = sub.load_v55_checkpoint_auto(name, spec)   # strict audit: raises on missing/unexpected keys
        out["denovo"][name] = (net.to(dev).eval(), tok)

    # 2) Scorers: same constructor arguments as the submission (read from each checkpoint's arch_cfg)
    ck = torch.load(w(PATHS["bienc"]), map_location="cpu", weights_only=False)
    ac = ck["arch_cfg"]
    net = sub.CASMIIsomerBiEncoderV2(d_model=ac["d_model"], n_heads=ac["n_heads"], enc_layers=ac["enc_layers"],
                                     ffn_dim=ac["ffn_dim"], emb_dim=ac["emb_dim"], mol_hidden=ac["mol_hidden"],
                                     mol_blocks=ac["mol_blocks"], fp_dim=ac["fp_dim"])
    net.load_state_dict(ck["model_state_dict"], strict=True)
    out["scorers"]["bienc"] = net.to(dev).eval()

    ck = torch.load(w(PATHS["fwdspec_m7"]), map_location="cpu", weights_only=False)
    ac = ck["arch_cfg"]
    net = sub.CASMIFwdSpecM7(atom_dim=ac["atom_dim"], d_model=ac["d_model"], n_heads=ac["n_heads"],
                             n_layers=ac["n_layers"], ffn_dim=ac["ffn_dim"], head_hidden=ac["head_hidden"],
                             fwd_bins=ac["fwd_bins"], nl_bins=ac["nl_bins"])
    net.load_state_dict(ck["model_state_dict"], strict=True)
    out["scorers"]["fwdspec_m7"] = net.to(dev).eval()

    ck = torch.load(w(PATHS["fwdspec_m11"]), map_location="cpu", weights_only=False)
    ac = ck["arch_cfg"]
    net = sub.CASMIFwdSpecM11(atom_dim=ac["atom_dim"], d_model=ac["d_model"], n_heads=ac["n_heads"],
                              n_layers=ac["n_layers"], ffn_dim=ac["ffn_dim"], head_hidden=ac["head_hidden"],
                              n_pool_q=ac["n_pool_q"], fwd_bins=ac["fwd_bins"], nl_bins=ac["nl_bins"], dropout=0.0)
    net.load_state_dict(ck["model_state_dict"], strict=True)
    out["scorers"]["fwdspec_m11"] = net.to(dev).eval()

    # 3) Rankers (pickles of LightGBM / CatBoost / scikit-learn objects)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # sklearn version warning: the scalers were pickled with 1.6.1
        for key in ("m2", "new4"):
            with open(w(PATHS[key]), "rb") as f:
                out["rankers"][key] = pickle.load(f)

    # 4) Indexes (numpy archives)
    if not skip_indexes:
        for key in ("tier0", "m8_analog"):
            if os.path.isfile(w(PATHS[key])):
                out["indexes"][key] = np.load(w(PATHS[key]), allow_pickle=False)
            else:
                print(f"[WARN] {PATHS[key]} missing (not shipped; build it, README section 2.6)")

    # 5) Third-party checkpoints: presence only (they are run by ms-pred inside the submission)
    for key in ("glacier", "iceberg_gen", "iceberg_inten"):
        assert os.path.isfile(w(PATHS[key])), f"missing {PATHS[key]}"

    out["load_seconds"] = time.time() - t0
    return out


def verify_sha256():
    man = json.load(open(w("_manifest_sha256.json")))
    bad = 0
    for e in man:
        p = w(e["local"])
        if not os.path.isfile(p):
            if e.get("shipped", True) is False:
                print(f"  [SKIP] {e['local']} (not shipped; build it, README section 2.6)")
                continue
            print(f"  [MISSING] {e['local']}")
            bad += 1
            continue
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        ok = h.hexdigest() == e["sha256"]
        bad += (not ok)
        print(f"  [{'OK ' if ok else 'BAD'}] {e['local']}")
    print(f"sha256: {len(man) - bad}/{len(man)} files OK")
    return bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-indexes", action="store_true")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify and not verify_sha256():
        sys.exit(1)

    parts = load_all(a.device, a.skip_indexes)
    print("\n" + "=" * 90)
    print("NEW4 components loaded")
    for name, (net, tok) in parts["denovo"].items():
        print(f"  denovo  {name:<8} {type(net).__name__:<36} {n_params(net)/1e6:6.1f} M params | "
              f"vocab {net.token_emb.num_embeddings} ({tok.backend_kind}) | max_gen_len {net.preferred_max_gen_len}")
    for name, net in parts["scorers"].items():
        print(f"  scorer  {name:<12} {type(net).__name__:<32} {n_params(net)/1e6:6.1f} M params")
    b = parts["rankers"]["new4"]
    print(f"  ranker  m2            {parts['rankers']['m2']['version']} | TF head {len(parts['rankers']['m2']['tf']['feat_cols'])} features")
    print(f"  ranker  new4          {b['version']} | global {len(b['global']['feat_cols'])} / "
          f"[M+H]+ {len(b['mh_spec']['feat_cols'])} / non-[M+H]+ {len(b['nonmh_spec']['feat_cols'])} features | top_k {b['top_k']}")
    print(f"                        cal [M+H]+ {b['cal_mh']}")
    print(f"                        cal other  {b['cal_nonmh']}")
    for name, z in parts["indexes"].items():
        print(f"  index   {name:<12} " + ", ".join(f"{k}{tuple(z[k].shape)}" for k in z.files[:6]))
    print(f"  loaded in {parts['load_seconds']:.1f} s on {a.device}")
    print("=" * 90)


if __name__ == "__main__":
    main()
