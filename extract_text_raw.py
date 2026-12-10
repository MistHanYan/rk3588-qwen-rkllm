"""Byte-level extraction of the text-only Qwen3.5 checkpoint (zero-copy, low RAM).

Reads the safetensors header, keeps `model.language_model.*` tensors, renames the
prefix to `model.*` (what Qwen3_5ForCausalLM expects) and streams the raw tensor
bytes into a new safetensors file.  No tensor is ever materialised in memory.

Usage: python extract_text_raw.py <src_dir> <dst_dir>
"""
import json
import os
import shutil
import struct
import sys

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)

src_path = os.path.join(src, "model.safetensors")
with open(src_path, "rb") as f:
    (hlen,) = struct.unpack("<Q", f.read(8))
    header = json.loads(f.read(hlen))

prefix = "model.language_model."
entries = []  # (new_name, dtype, shape, old_start, old_end)
for k, v in header.items():
    if k == "__metadata__":
        continue
    if not k.startswith(prefix):
        continue
    s, e = v["data_offsets"]
    entries.append(("model." + k[len(prefix):], v["dtype"], v["shape"], s, e))

print(f"kept {len(entries)} tensors, dropped {len(header) - 1 - len(entries)}")

# Rebuild header with contiguous offsets in the same order.
new_header = {}
offset = 0
for i, (name, dtype, shape, s, e) in enumerate(entries):
    n = e - s
    new_header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + n]}
    entries[i] = (name, dtype, shape, s, e, n)
    offset += n

meta = header.get("__metadata__")
if meta:
    new_header["__metadata__"] = meta

hjson = json.dumps(new_header, separators=(",", ":")).encode("utf-8")
pad = (8 - len(hjson) % 8) % 8
hjson += b" " * pad

dst_path = os.path.join(dst, "model.safetensors")
with open(src_path, "rb") as fin, open(dst_path, "wb") as fout:
    fin.seek(8 + hlen)
    data_base = 8 + hlen
    fout.write(struct.pack("<Q", len(hjson)))
    fout.write(hjson)
    for name, dtype, shape, s, e, n in entries:
        fin.seek(data_base + s)
        remaining = n
        while remaining:
            chunk = fin.read(min(remaining, 64 << 20))
            if not chunk:
                raise IOError("unexpected EOF for " + name)
            fout.write(chunk)
            remaining -= len(chunk)

cfg = json.load(open(os.path.join(src, "config.json")))
tc = dict(cfg["text_config"])
tc["architectures"] = ["Qwen3_5ForCausalLM"]
tc["model_type"] = "qwen3_5_text"
tc.pop("mtp_num_hidden_layers", None)
tc.pop("mtp_use_dedicated_embeddings", None)
tc["tie_word_embeddings"] = True
with open(os.path.join(dst, "config.json"), "w") as f:
    json.dump(tc, f, indent=2)

for name in (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "generation_config.json",
):
    p = os.path.join(src, name)
    if os.path.exists(p):
        shutil.copy(p, os.path.join(dst, name))

print("done ->", dst, os.path.getsize(dst_path), "bytes")
