#!/bin/sh
# Qwen3.5-4B on RK3588 / RKLLM. Usage: ./run.sh [max_new_tokens]
cd "$(dirname "$0")" || exit 1

export LD_LIBRARY_PATH=./runtime/lib:$LD_LIBRARY_PATH

MAX_NEW_TOKENS="${1:-2048}"
MAX_CONTEXT=16384   # must equal the max_context used at conversion time

exec ./demo/llm_demo ./model/Qwen3.5-4B-w8a8-rk3588-16k.rkllm \
    "$MAX_NEW_TOKENS" "$MAX_CONTEXT"
