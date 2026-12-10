#!/bin/bash
set -u
BASE="https://www.modelscope.cn/models/Qwen/Qwen3.5-4B/resolve/master"
DEST="$HOME/rkllm_work/models/Qwen3.5-4B"
mkdir -p "$DEST"
FILES="config.json chat_template.jinja merges.txt tokenizer.json tokenizer_config.json vocab.json model.safetensors.index.json model.safetensors-00001-of-00002.safetensors model.safetensors-00002-of-00002.safetensors"
for f in $FILES; do
  echo "===== $f $(date +%H:%M:%S) ====="
  curl -fL -C - --retry 8 --retry-delay 5 --retry-all-errors \
       --connect-timeout 20 -o "$DEST/$f" "$BASE/$f"
  echo "exit=$? size=$(stat -c %s "$DEST/$f" 2>/dev/null)"
done
echo "ALL_DONE $(date +%H:%M:%S)"
