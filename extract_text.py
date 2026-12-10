"""Extract the text-only Qwen3.5 checkpoint from the VL (ConditionalGeneration) weights.

The RKLLM .rkllm target is a text-only LLM; the vision tower and the MTP
(multi-token prediction) head are not part of the exported graph.  This script
keeps only `model.language_model.*`, renames the prefix to `model.*` which is
what Qwen3_5ForCausalLM expects, and writes a text-config.json.

Usage: python extract_text.py <src_dir> <dst_dir>
"""
import json
import os
import shutil
import sys

from safetensors.torch import load_file, save_file

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)

print("loading tensors ...", flush=True)
sd = load_file(os.path.join(src, "model.safetensors"))

prefix = "model.language_model."
out = {}
dropped = 0
for k, v in sd.items():
    if k.startswith(prefix):
        out["model." + k[len(prefix):]] = v
    else:
        dropped += 1
print(f"kept {len(out)} tensors, dropped {dropped}", flush=True)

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

print("writing safetensors ...", flush=True)
save_file(out, os.path.join(dst, "model.safetensors"), metadata={"format": "pt"})
print("done ->", dst, flush=True)
