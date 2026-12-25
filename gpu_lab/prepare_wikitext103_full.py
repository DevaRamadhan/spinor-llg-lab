"""
Download & prepare the FULL raw-byte WikiText-103 training corpus (Salesforce/wikitext, wikitext-103-raw-v1).

Downloads train/0.parquet and train/1.parquet (~290 MiB compressed), extracts ALL raw UTF-8 bytes
(~539 MB) to `data/wikitext103/train_full.bin`, removes temporary parquets, and writes SHA-256 manifest.
Also ensures `data/wikitext103/val.bin` is present.
"""

from __future__ import annotations
import hashlib
import json
import os
import urllib.request
import pyarrow.parquet as pq

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "data", "wikitext103")

TRAIN_SHARDS = [
    "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-103-raw-v1/train/0.parquet",
    "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-103-raw-v1/train/1.parquet",
]
VAL_URL = "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-103-raw-v1/validation/0.parquet"


def _download(url: str, dst: str) -> None:
    print(f"Downloading {url} -> {dst} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "spinor-llg-lab/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(dst, "wb") as f:
        total = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)
    print(f"  downloaded {total / (1024 * 1024):.2f} MiB", flush=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    full_bin = os.path.join(OUT_DIR, "train_full.bin")
    val_bin = os.path.join(OUT_DIR, "val.bin")
    manifest_fp = os.path.join(OUT_DIR, "manifest_full.json")

    if os.path.exists(full_bin) and os.path.exists(val_bin) and os.path.exists(manifest_fp):
        print(f"Full WikiText-103 already prepared at {full_bin} ({os.path.getsize(full_bin):,} B)", flush=True)
        return

    tmp_files = []
    h = hashlib.sha256()
    written = 0
    try:
        with open(full_bin, "wb") as f:
            for idx, url in enumerate(TRAIN_SHARDS):
                tmp = os.path.join(OUT_DIR, f"_tmp_train{idx}.parquet")
                tmp_files.append(tmp)
                _download(url, tmp)
                table = pq.read_table(tmp, columns=["text"])
                for line in table["text"].to_pylist():
                    if not line:
                        continue
                    b = (line if line.endswith("\n") else (line + "\n")).encode("utf-8")
                    f.write(b)
                    h.update(b)
                    written += len(b)
                print(f"  extracted shard {idx}: cumulative {written:,} B ({written / 1e6:.2f} MB)", flush=True)

        if not os.path.exists(val_bin):
            tmp_v = os.path.join(OUT_DIR, "_tmp_val0.parquet")
            tmp_files.append(tmp_v)
            _download(VAL_URL, tmp_v)
            table = pq.read_table(tmp_v, columns=["text"])
            with open(val_bin, "wb") as fv:
                for line in table["text"].to_pylist():
                    if not line:
                        continue
                    b = (line if line.endswith("\n") else (line + "\n")).encode("utf-8")
                    fv.write(b)
    finally:
        for fp in tmp_files:
            if os.path.exists(fp):
                os.remove(fp)

    manifest = {
        "source": "Salesforce/wikitext (wikitext-103-raw-v1, train shards 0+1)",
        "train_file": "train_full.bin",
        "train_bytes": written,
        "train_sha256": h.hexdigest(),
        "val_bytes": os.path.getsize(val_bin),
    }
    with open(manifest_fp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("Prepared FULL WikiText-103 raw byte corpus:", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
