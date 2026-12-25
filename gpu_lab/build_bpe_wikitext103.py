"""
Round 6 Track 6A — Deterministic Byte-Level BPE Tokenizer (`V = 8,192`) on Full 539.3 MB WikiText-103.

Trains a lossless GPT-2-style Byte-Level BPE tokenizer strictly on `data/wikitext103/train_full.bin`
(ZERO `val.bin` leakage!), reserving 16 canonical single-token agent/tool control tags at IDs 0..15 so
Track 6A (Language Modeling) and Track 6B (Live Multi-Step Tool-Calling + CarbonBrain v4 DDR5 Agent)
share the EXACT same `V = 8,192` embedding/readout matrix with `strict=True` weight transfer!

Outputs (inside gitignored `data/wikitext103/bpe_8192/` + committed metadata copy in `results/gpu/round6/`):
  - `tokenizer.json`     : Fast Rust `tokenizers` serialized model
  - `train_full_ids.bin` : uint16 memmap of full WikiText-103 train token stream
  - `val_ids.bin`        : uint16 memmap of full WikiText-103 validation token stream
  - `meta.json`          : exact byte/token counts, compression ratio (`val_bytes_per_tok`), SHA-256,
                           and lossless UTF-8 roundtrip verification on `val.bin`.
"""

from __future__ import annotations
import hashlib
import json
import os
import time
from typing import List
import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SPECIAL_TOKENS: List[str] = [
    "<|pad|>",          # 0
    "<|bos|>",          # 1
    "<|eos|>",          # 2
    "<CALL_SEARCH>",    # 3
    "</CALL_SEARCH>",   # 4
    "<CALL_CALC>",      # 5
    "</CALL_CALC>",     # 6
    "<RES>",            # 7
    "</RES>",           # 8
    "<ERR_EMPTY>",      # 9
    "<ANS>",            # 10
    "</ANS>",           # 11
    "<END>",            # 12
    "<Q>",              # 13
    "</Q>",             # 14
    "<STEP>",           # 15
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def encode_file_chunked(tok: Tokenizer, path: str, out_bin: str, chunk_bytes: int = 8 * 1024 * 1024) -> tuple[int, int]:
    """Encode a large UTF-8 text file cleanly using multi-threaded `tok.encode_batch` on line batches!"""
    total_bytes = os.path.getsize(path)
    total_tokens = 0
    with open(path, "rb") as fin, open(out_bin, "wb") as fout:
        carry = b""
        while True:
            buf = fin.read(chunk_bytes)
            if not buf:
                if carry:
                    txt = carry.decode("utf-8", errors="replace")
                    ids = np.array(tok.encode(txt).ids, dtype=np.uint16)
                    fout.write(ids.tobytes())
                    total_tokens += len(ids)
                break
            data = carry + buf
            nl = data.rfind(b"\n")
            if nl == -1:
                piece, carry = data[:-4], data[-4:]
            else:
                piece, carry = data[: nl + 1], data[nl + 1 :]
            # Split into line blocks (~4KB each) keeping exact trailing newlines for 12-thread Rust encode_batch!
            txt = piece.decode("utf-8", errors="replace")
            lines = txt.splitlines(keepends=True)
            encs = tok.encode_batch(lines)
            flat = np.fromiter((tid for e in encs for tid in e.ids), dtype=np.uint16)
            fout.write(flat.tobytes())
            total_tokens += len(flat)
    return total_bytes, total_tokens


def main():
    t0 = time.perf_counter()
    data_dir = os.path.join(_REPO_ROOT, "data", "wikitext103")
    train_path = os.path.join(data_dir, "train_full.bin")
    val_path = os.path.join(data_dir, "val.bin")
    out_dir = os.path.join(data_dir, "bpe_8192")
    os.makedirs(out_dir, exist_ok=True)
    r6_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round6")
    os.makedirs(r6_dir, exist_ok=True)

    vocab_size = 8192
    tok_path = os.path.join(out_dir, "tokenizer.json")
    train_ids_path = os.path.join(out_dir, "train_full_ids.bin")
    val_ids_path = os.path.join(out_dir, "val_ids.bin")

    if os.path.exists(tok_path):
        print(f"[BPE V={vocab_size}] Reusing trained {tok_path}...", flush=True)
        tok = Tokenizer.from_file(tok_path)
        t_train = 0.0
    else:
        print(f"[BPE V={vocab_size}] Training Byte-Level BPE strictly on {train_path} (zero val leakage)...", flush=True)
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tok.train(files=[train_path], trainer=trainer)
        tok.save(tok_path)
        t_train = time.perf_counter() - t0
        print(f"  Trained & saved {tok_path} in {t_train:.1f}s (vocab={tok.get_vocab_size()})", flush=True)

    assert tok.get_vocab_size() == vocab_size, f"Expected vocab {vocab_size}, got {tok.get_vocab_size()}"
    for idx, st in enumerate(SPECIAL_TOKENS):
        got = tok.token_to_id(st)
        assert got == idx, f"Special token {st} mapped to {got}, expected {idx}"

    # Encode train & val losslessly
    t1 = time.perf_counter()
    tr_bytes, tr_toks = encode_file_chunked(tok, train_path, train_ids_path)
    va_bytes, va_toks = encode_file_chunked(tok, val_path, val_ids_path)
    t_enc = time.perf_counter() - t1

    # Verify exact roundtrip fidelity on val.bin!
    va_raw_txt = open(val_path, "rb").read().decode("utf-8", errors="replace")
    va_ids = np.fromfile(val_ids_path, dtype=np.uint16)
    assert len(va_ids) == va_toks
    va_decoded = tok.decode(va_ids.tolist(), skip_special_tokens=False)
    roundtrip_exact = (va_decoded == va_raw_txt)
    assert roundtrip_exact, f"Val roundtrip mismatch! raw_len={len(va_raw_txt)}, dec_len={len(va_decoded)}"

    # Verify special token roundtrip cleanly
    probe = "<Q> What is 12 + 34? </Q><CALL_SEARCH> query </CALL_SEARCH><RES> snippet </RES><ERR_EMPTY><CALL_CALC> 12 + 34 </CALL_CALC><ANS> 46 </ANS><END>"
    probe_ids = tok.encode(probe).ids
    for st in ("<Q>", "</Q>", "<CALL_SEARCH>", "</CALL_SEARCH>", "<RES>", "</RES>", "<ERR_EMPTY>", "<CALL_CALC>", "</CALL_CALC>", "<ANS>", "</ANS>", "<END>"):
        assert tok.token_to_id(st) in probe_ids, f"Special token {st} failed single-token encoding!"

    tr_bpt = tr_bytes / float(tr_toks)
    va_bpt = va_bytes / float(va_toks)
    meta = {
        "vocab_size": vocab_size,
        "special_tokens": {st: idx for idx, st in enumerate(SPECIAL_TOKENS)},
        "train_bytes": tr_bytes,
        "train_tokens": tr_toks,
        "train_bytes_per_tok": round(tr_bpt, 6),
        "val_bytes": va_bytes,
        "val_tokens": va_toks,
        "val_bytes_per_tok": round(va_bpt, 6),
        "val_roundtrip_exact": roundtrip_exact,
        "train_s": round(t_train, 2),
        "encode_s": round(t_enc, 2),
        "tokenizer_sha256": sha256_file(tok_path),
        "train_ids_sha256": sha256_file(train_ids_path),
        "val_ids_sha256": sha256_file(val_ids_path),
    }
    for mp in (os.path.join(out_dir, "meta.json"), os.path.join(r6_dir, "bpe_8192_meta.json")):
        with open(mp, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    print(
        f"  Encoded full WikiText-103 in {t_enc:.1f}s | "
        f"train={tr_toks:,} tok ({tr_bpt:.4f} B/tok) | "
        f"val={va_toks:,} tok ({va_bpt:.4f} B/tok) | roundtrip_exact={roundtrip_exact}",
        flush=True,
    )


if __name__ == "__main__":
    main()
