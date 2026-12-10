#!/bin/sh
# Run the standard Qwen3.5-4B benchmark suite on the board.
cd "$(dirname "$0")" || exit 1
export LD_LIBRARY_PATH=./runtime/lib:$LD_LIBRARY_PATH
M=./model/Qwen3.5-4B-w8a8-rk3588-16k.rkllm

echo "################ short QA ################"
./demo/bench2 "$M" ./test/short.txt 64 16384

echo "################ 4K needle ################"
./demo/bench2 "$M" ./test/needle_4k.txt 16 16384

echo "################ 15K needle ################"
./demo/bench2 "$M" ./test/needle_15k.txt 16 16384

echo "################ 15K long answer ################"
./demo/bench2 "$M" ./test/needle_15k_essay.txt 200 16384
