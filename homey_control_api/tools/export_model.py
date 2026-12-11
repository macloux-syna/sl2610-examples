#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Synaptics Incorporated.
"""Convert a Hugging Face BERT-style sentence-embedding model to the numpy files
that textcmd.py loads on the board (no torch, no onnxruntime needed there).

    python3 tools/export_model.py HF_DIR OUT_DIR

HF_DIR holds config.json, tokenizer.json (Unigram) and model.safetensors.
OUT_DIR gets:
    word_emb.npy   word embeddings, float16, memory-mapped on the board
    weights.npz    every other tensor, float32, dense weights pre-transposed
    vocab.json     [[piece, score], ...] in id order, plus the special ids
    config.json    the few numbers the encoder needs
"""
import json
import os
import struct
import sys

import numpy as np

DT = {"F32": np.float32, "F16": np.float16, "I64": np.int64}


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    out = {}
    for name, h in header.items():
        if name == "__metadata__":
            continue
        a, b = h["data_offsets"]
        out[name] = np.frombuffer(raw[base + a:base + b], dtype=DT[h["dtype"]]).reshape(h["shape"])
    return out


def main(src, dst):
    os.makedirs(dst, exist_ok=True)
    cfg = json.load(open(os.path.join(src, "config.json")))
    tok = json.load(open(os.path.join(src, "tokenizer.json")))
    t = read_safetensors(os.path.join(src, "model.safetensors"))
    if tok["model"]["type"] != "Unigram":
        sys.exit("only Unigram (sentencepiece) tokenizers are supported")

    np.save(os.path.join(dst, "word_emb.npy"), t["embeddings.word_embeddings.weight"].astype(np.float16))
    w = {}
    for k, v in t.items():
        if k in ("embeddings.word_embeddings.weight", "embeddings.position_ids") or k.startswith("pooler."):
            continue
        v = v.astype(np.float32)
        if k.endswith(".weight") and v.ndim == 2 and "embeddings" not in k:
            v = np.ascontiguousarray(v.T)          # y = x @ W
        w[k] = v
    np.savez(os.path.join(dst, "weights.npz"), **w)

    special = {a["content"]: a["id"] for a in tok["added_tokens"]}
    json.dump({"pieces": tok["model"]["vocab"], "unk_id": tok["model"]["unk_id"],
               "bos_id": special["<s>"], "eos_id": special["</s>"], "pad_id": special["<pad>"]},
              open(os.path.join(dst, "vocab.json"), "w"), ensure_ascii=False, separators=(",", ":"))
    json.dump({"layers": cfg["num_hidden_layers"], "heads": cfg["num_attention_heads"],
               "hidden": cfg["hidden_size"], "eps": cfg["layer_norm_eps"],
               "max_len": 128, "source": cfg.get("_name_or_path", "")},
              open(os.path.join(dst, "config.json"), "w"), indent=2)
    for f in sorted(os.listdir(dst)):
        print("%-14s %6.1f MB" % (f, os.path.getsize(os.path.join(dst, f)) / 1e6))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
