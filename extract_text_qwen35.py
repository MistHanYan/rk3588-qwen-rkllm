#!/usr/bin/env python3
"""Extract the text LM from the Qwen3.5-4B VL checkpoint for RKLLM conversion.

Drops model.visual.* and mtp.* and strips the model.language_model. prefix,
then writes a text-only config next to the weights.
"""
import json, os, shutil, sys
from safetensors import safe_open
from safetensors.torch import save_file

SRC = os.path.expanduser("~/rkllm_work/models/Qwen3.5-4B")
DST = os.path.expanduser("~/rkllm_work/models/Qwen3.5-4B-text")
PREFIX = "model.language_model."

os.makedirs(DST, exist_ok=True)

# 1. collect text weights from both shards
tensors = {}
skipped = 0
for name in sorted(os.listdir(SRC)):
    if not name.endswith(".safetensors"):
        continue
    path = os.path.join(SRC, name)
    print(f"reading {name}", flush=True)
    with safe_open(path, framework="pt", device="cpu") as f:
        for key in f.keys():
            if key.startswith(PREFIX):
                tensors["model." + key[len(PREFIX):]] = f.get_tensor(key)
            else:
                skipped += 1
print(f"text tensors: {len(tensors)}, skipped (visual/mtp): {skipped}", flush=True)

out_weights = os.path.join(DST, "model.safetensors")
save_file(tensors, out_weights, metadata={"format": "pt"})
print("wrote", out_weights, os.path.getsize(out_weights), flush=True)

# 2. text config derived from the VL config's text_config
src_cfg = json.load(open(os.path.join(SRC, "config.json")))
cfg = dict(src_cfg["text_config"])
cfg["architectures"] = ["Qwen3_5ForCausalLM"]
cfg["eos_token_id"] = 248046          # <|im_end|>, chat stop token
cfg["pad_token_id"] = 248044          # <|endoftext|>
json.dump(cfg, open(os.path.join(DST, "config.json"), "w"), indent=2)
print("wrote config.json", flush=True)

json.dump({
    "_from_model_config": True,
    "eos_token_id": [248046, 248044],
    "pad_token_id": 248044,
    "use_cache": True,
}, open(os.path.join(DST, "generation_config.json"), "w"), indent=2)

for f in ("chat_template.jinja", "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json"):
    shutil.copy2(os.path.join(SRC, f), os.path.join(DST, f))
print("done", flush=True)
