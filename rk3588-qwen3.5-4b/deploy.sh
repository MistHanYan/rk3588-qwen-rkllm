#!/bin/bash
# Install and start the Qwen3.5-4B services. Run as root:
#   echo <password> | sudo -S bash deploy.sh
set -e
D=/home/mist/rk3588-qwen3.5-4b

# flask_server.py loads the runtime as ./lib/librkllmrt.so relative to its workdir
mkdir -p "$D/server/lib"
ln -sfn ../../runtime/lib/librkllmrt.so "$D/server/lib/librkllmrt.so"

install -m 644 "$D/server/qwen35-rkllm.service" /etc/systemd/system/
install -m 644 "$D/server/qwen35-openai.service" /etc/systemd/system/
systemctl daemon-reload
systemctl disable --now qwen38-rkllm qwen38-openai 2>/dev/null || true

systemctl enable --now qwen35-rkllm
# wait for the backend model to load (init takes ~5-15 s)
for i in $(seq 1 180); do
  (echo > /dev/tcp/127.0.0.1/8080) 2>/dev/null && break
  sleep 1
done
systemctl enable --now qwen35-openai
sleep 2
systemctl --no-pager --lines=5 status qwen35-rkllm qwen35-openai || true
echo "--- listening ---"
ss -ltnp | grep -E ':8080|:8090' || true
