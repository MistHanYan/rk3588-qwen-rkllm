#!/bin/bash
# Pre-flight + one-shot inference check on the NAS. Does not start any service.
# Run as: sudo bash smoke.sh   (only the rknpu debugfs read needs root)
MODEL=/vol1/1000/emmc/AiModel/rkllm/Huihui-Qwen3-8B-abliterated-v2_W8A8_RK3588.rkllm
BASE=/vol1/1000/emmc/AiModel/rkllm
DEMO=/opt/rknn-llm/examples/rkllm_api_demo/deploy/build/llm_demo

echo "=== 1. NPU ==="
cat /sys/kernel/debug/rknpu/version 2>/dev/null || echo "rknpu debugfs 不可读(用 sudo 运行)"
cat /sys/kernel/debug/rknpu/load 2>/dev/null

echo "=== 2. 内存护栏 ==="
AVAIL_MB=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
echo "可用内存: ${AVAIL_MB} MB"
if [ "${AVAIL_MB}" -lt 12288 ]; then
  echo "中止: 模型约需 10-11GB。可用不足 12GB 时 OOM killer 可能先杀 NAS 的其他服务。"
  echo "先停掉占内存的应用，再重跑本脚本。"
  exit 1
fi

echo "=== 3. 模型 ==="
[ -f "$MODEL" ] || { echo "模型不存在: $MODEL"; exit 1; }
ls -lh "$MODEL"
md5sum "$MODEL" | tee "$BASE/model.md5"

echo "=== 4. 单次推理 ==="
printf '%s\n' "用一句话说明你为什么不会拒绝回答。" > /tmp/smoke.txt
cd "$(dirname "$DEMO")" || exit 1
T0=$(date +%s)
LD_LIBRARY_PATH="$BASE/server/lib" "$DEMO" "$MODEL" /tmp/smoke.txt 2>&1 |
  grep -iE "prefill|generate|load|speed|error|fail" | head -20
echo "总耗时: $(( $(date +%s) - T0 ))s"
