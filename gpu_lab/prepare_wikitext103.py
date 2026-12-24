"""
Download & prepare a clean raw-byte WikiText-103 corpus (Salesforce/wikitext, wikitext-103-raw-v1).

Downloads:
  - train/0.parquet      -> extracts first 100,000,000 raw UTF-8 bytes -> data/wikitext103/train_100m.bin
  - validation/0.parquet -> extracts entire official validation split  -> data/wikitext103/val.bin

Removes temporary parquet files after extraction and records SHA-256 hashes in data/wikitext103/manifest.json.
Note: `data/` is gitignored; raw corpora are never committed to GitHub.
"""

from __future__ import annotations
import hashlib
import json
import os
import urllib.request
import pyarrow.parquet as pq

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "data", "wikitext103")

URLS = {
    "train": "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-103-raw-v1/train/0.parquet",
    "validation": "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-103-raw-v1/validation/0.parquet",
}
TRAIN_MAX_BYTES = 100_000_000


def _download(url: str, dst: str) -> None:
    print(f"Downloading {url} -> {dst} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "spinor-llg-lab/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dst, "wb") as f:
        total = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)
    print(f"  downloaded {total / (1024 * 1024):.2f} MiB", flush=True)


def _extract_bytes(pq_path: str, bin_path: str, max_bytes: int | None) -> tuple[int, str]:
    table = pq.read_table(pq_path, columns=["text"])
    texts = table["text"].to_pylist()
    h = hashlib.sha256()
    written = 0
    with open(bin_path, "wb") as f:
        for line in texts:
            if not line:
                continue
            b = (line if line.endswith("\n") else (line + "\n")).encode("utf-8")
            if max_bytes is not None and written + len(b) > max_bytes:
                b = b[: max_bytes - written]
            f.write(b)
            h.update(b)
            written += len(b)
            if max_bytes is not None and written >= max_bytes:
                break
    return written, h.hexdigest()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    train_bin = os.path.join(OUT_DIR, "train_100m.bin")
    val_bin = os.path.join(OUT_DIR, "val.bin")
    manifest_fp = os.path.join(OUT_DIR, "manifest.json")

    if os.path.exists(train_bin) and os.path.exists(val_bin) and os.path.exists(manifest_fp):
        print(f"WikiText-103 byte corpus already prepared at {OUT_DIR}", flush=True)
        return

    tmp_tr = os.path.join(OUT_DIR, "_tmp_train0.parquet")
    tmp_va = os.path.join(OUT_DIR, "_tmp_val0.parquet")
    try:
        _download(URLS["train"], tmp_tr)
        _download(URLS["validation"], tmp_va)
        n_tr, h_tr = _extract_bytes(tmp_tr, train_bin, TRAIN_MAX_BYTES)
        n_va, h_va = _extract_bytes(tmp_va, val_bin, None)
    finally:
        for fp in (tmp_tr, tmp_va):
            if os.path.exists(fp):
                os.remove(fp)

    manifest = {
        "source": "Salesforce/wikitext (wikitext-103-raw-v1)",
        "train_file": "train_100m.bin",
        "train_bytes": n_tr,
        "train_sha256": h_tr,
        "val_file": "val.bin",
        "val_bytes": n_va,
        "val_sha256": h_va,
    }
    with open(manifest_fp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("Prepared WikiText-103 raw byte corpus:", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
