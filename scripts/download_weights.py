#!/usr/bin/env python3
"""Re-download the weights and indexes of the final NEW4 submission from Kaggle.

The files are the outputs of the training notebooks (Kaggle "notebook output") and three Kaggle datasets.
They land in the same layout as `weights/` and are checked against `weights/_manifest_sha256.json` (the 21 files NEW4 loads).

Usage:
    export KAGGLE_API_TOKEN=...            # or ~/.kaggle/kaggle.json
    python scripts/download_weights.py                  # everything into ./weights
    python scripts/download_weights.py --only indexes   # only local paths starting with "indexes"
    python scripts/download_weights.py --verify         # only check sha256 of files already present

Needs `pip install kaggle` (tested with kaggle 1.8.3). The notebooks and datasets belong to the
Kaggle user `lorenzopedrini`; private ones need that account's token.
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WEIGHTS = os.path.join(ROOT, "weights")
MANIFEST = os.path.join(WEIGHTS, "_manifest_sha256.json")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def list_kernel_outputs(api, owner, slug):
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    files, token = [], None
    with api.build_kaggle_client() as kc:
        while True:
            req = ApiListKernelSessionOutputRequest()
            req.user_name, req.kernel_slug, req.page_size = owner, slug, 500
            if token:
                req.page_token = token
            resp = kc.kernels.kernels_api_client.list_kernel_session_output(req)
            files.extend(resp.files)
            token = resp.next_page_token
            if not token:
                return files


def fetch(url, out):
    import requests
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(out + ".part", "wb") as f:
            for chunk in r.iter_content(1 << 22):
                f.write(chunk)
    os.replace(out + ".part", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="download only entries whose local path starts with this prefix")
    ap.add_argument("--verify", action="store_true", help="only verify files already on disk")
    args = ap.parse_args()

    entries = [e for e in json.load(open(MANIFEST)) if e["local"].startswith(args.only)]
    if not args.verify:
        import kaggle  # authenticates on import
        api = kaggle.api
        kernel_cache, done_datasets = {}, set()
        for e in entries:
            out = os.path.join(WEIGHTS, e["local"])
            if os.path.exists(out) and sha256(out) == e["sha256"]:
                print(f"[skip] {e['local']}")
                continue
            src = e["source"]
            if "/code/" in src:
                owner, slug = src.split("/code/")[1].split("/")
                if slug not in kernel_cache:
                    kernel_cache[slug] = {it.file_name: it.url for it in list_kernel_outputs(api, owner, slug)}
                url = kernel_cache[slug].get(e["kaggle_path"])
                if url is None:
                    sys.exit(f"{e['kaggle_path']} is no longer in the output of {src} (notebook re-run?)")
                print(f"[get ] {e['local']}  <- {src}")
                fetch(url, out)
            else:
                ref = src.split("/datasets/")[1]
                if ref in done_datasets:
                    continue
                print(f"[get ] dataset {ref} -> {os.path.dirname(out)}")
                api.dataset_download_files(ref, path=os.path.dirname(out), unzip=True, quiet=True)
                done_datasets.add(ref)

    bad = 0
    for e in entries:
        p = os.path.join(WEIGHTS, e["local"])
        ok = os.path.exists(p) and sha256(p) == e["sha256"]
        bad += not ok
        print(f"[{'ok' if ok else 'BAD'}] {e['local']}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
