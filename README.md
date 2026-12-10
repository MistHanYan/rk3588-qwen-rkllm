# RK3588 上的 Qwen 模型（RKLLM / NPU）

把 Qwen3.5-4B、Qwen3.8-4B 与 Huihui-Qwen3-8B-abliterated-v2 转换、部署到 RK3588 NPU 的完整工作目录：转换脚本、板端 demo、OpenAI 兼容服务、基准测试与实测数据。

三个子项目的细节分别见各自的 README：

| 目录 | 内容 | 状态 |
|---|---|---|
| [`rk3588-qwen3.5-4b/`](rk3588-qwen3.5-4b/README.md) | Qwen3.5-4B → RKLLM w8a8 16K，板端服务与实测 | 已转换并部署，**模型文件未随仓库提供**（仅在板子 `/home/mist/rk3588-qwen3.5-4b`） |
| [`rk3588-qwen3.8-4b/`](rk3588-qwen3.8-4b/README.md) | Qwen3.8-4B → RKLLM w8a8 16K，板端服务与实测 | 已转换，模型随 [Release](../../releases) 分片发布 |
| [`rk3588-qwen3-8b-abliterated/`](rk3588-qwen3-8b-abliterated/README.md) | Huihui-Qwen3-8B-abliterated-v2 → RKLLM w8a8 4K，NAS 部署脚本与限制记录 | 已转换，模型随 [Release](../../releases) 分片发布 |

根目录其余脚本是转换/下载辅助脚本（`dl_qwen35.sh`、`extract_text*.py`），以及板子旁路网络调试用的 EasyTier 编排和哈希重置脚本。

## 模型下载

两个模型都按 <2 GiB 分片发布，各自带 `join.sh` 和 `SHA256SUMS`。

### Qwen3.8-4B w8a8 / 16K

5.20 GiB 的 `.rkllm` 被切成 3 个分片，放在
[Releases](../../releases) 里，同时提供 `SHA256SUMS` 和 `join.sh`：

```bash
# 下载 release 里的全部文件后
sh join.sh
# 产出 Qwen3.8-4B-w8a8-rk3588-16k.rkllm，并自动校验 SHA256
```

成品校验值：

```
e52818a740adb80f894316222b19a2c3d39b4460bba42a44047219f72b65ed7d  Qwen3.8-4B-w8a8-rk3588-16k.rkllm
```

### Huihui-Qwen3-8B-abliterated-v2 w8a8 / 4K

8.86 GB，切成 5 个分片（tag `qwen3-8b-abliterated-w8a8-rk3588-4k`）：

```bash
sh join.sh   # 产出 Huihui-Qwen3-8B-abliterated-v2_W8A8_RK3588.rkllm 并校验
```

成品校验值：

```
fa648bf52e180d6f076192f5c11a12697dcd2af69b2311905e3fdd207c1757d6  Huihui-Qwen3-8B-abliterated-v2_W8A8_RK3588.rkllm
```

## 板端快速开始

```bash
# 以 3.8 为例，把整个目录推到板子
adb push rk3588-qwen3.8-4b /data/
adb shell
cd /data/rk3588-qwen3.8-4b
export LD_LIBRARY_PATH=./runtime/lib:$LD_LIBRARY_PATH
./demo/llm_demo ./model/Qwen3.8-4B-w8a8-rk3588-16k.rkllm 2048 16384
```

`max_context_len` 必须是 16384（与转换时一致），运行时报
`Max_context[...] must be less than the model's max_context_limit[16384]` 即说明传大了。

## 转换要点

- 工具链：rkllm-toolkit 1.3.1（Python 3.11，x86_64 Linux/WSL）
- 量化：`w8a8`（rk3588 不支持 `w4a16*`），`optimization_level=1`，`num_npu_core=3`
- 上下文：`max_context=16384`（工具链上限）
- 源权重：Qwen3.5 / Qwen3.8 的 HF BF16（文本塔），GGUF 加载器不认 `qwen35` 架构，不能直接拿 GGUF 转
- 内存：权重约 5.2 GB + 16K KV cache 约 0.5 GB，16 GB 板实测峰值约 5.3 GB
- 速度（w8a8）：短上下文 decode ≈ 5.8 tok/s，15K prefill ≈ 23 tok/s，瓶颈是权重带宽

复现脚本见各子目录 README 的「复现 / 重新转换」一节。
