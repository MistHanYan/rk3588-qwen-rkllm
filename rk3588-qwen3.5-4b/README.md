# Qwen3.5-4B → RK3588 NPU（RKLLM，w8a8，16K 上下文）

把 ModelScope 上 `diodel/Qwen3.5-4B-Q4_K_M-GGUF` 所基于的 `Qwen/Qwen3.5-4B` 转成 RK3588 NPU 可运行的 RKLLM 模型，`max_context` 在转换时固定为 **16384**，并部署为开机自启的 OpenAI 兼容服务。

## 关于原 GGUF（重要）

- 原链接是 `Qwen3.5-4B` 的 **Q4_K_M GGUF**（2.7 GB，架构 `qwen35`）。
- rkllm-toolkit 1.3.1 的 GGUF 加载器**不支持 `qwen35` 架构**，不能直接拿 GGUF 转。
- 因此使用同仓库原版 HF BF16 权重（2 个分片，9.32 GB，SHA256 与 ModelScope 一致），数值等价。
- **4-bit 在 RK3588 上不可用**：1.3.1 对 `rk3588` 明确拒绝 `w4a16` / `w4a16_g32` / `w4a16_g128`
  （`target_platform: rk3588 not support quantized_dtype`），只能导出 `w8a8`，成品 5.58 GB。
  想要真正 4-bit 只能换 CPU/llama.cpp 路线，NPU 走不通。

## 转换参数

| 项 | 值 |
|---|---|
| 工具链 | rkllm-toolkit 1.3.1（Python 3.11，x86_64 WSL） |
| 目标平台 | `rk3588`，`num_npu_core=3` |
| 量化 | `w8a8`，`optimization_level=1`，`quantized_algorithm=normal` |
| 上下文 | `max_context=16384` |
| 源权重 | `Qwen/Qwen3.5-4B` BF16（9.32 GB，两分片 SHA256 校验通过） |
| 成品 | `Qwen3.5-4B-w8a8-rk3588-16k.rkllm`，5,578,806,628 B |
| SHA256 | `81ab7887e0b93d0145a9245e1ac45db2ace0896038a28727f3242d1db8bb569f` |
| 模型结构 | 32 层，每 4 层 1 层全注意力、其余 Gated DeltaNet；16 头 / 4 KV 头 / head_dim 256；词表 248320 |

转换时从 VL checkpoint 抽出纯文本部分（`model.language_model.*` → `model.*`，426 个张量），
丢弃 `model.visual.*`（297 个）与 `mtp.*`（15 个）。`.rkllm` 为纯文本 LLM，不含视觉塔。

复现脚本（`extract_text_qwen35.py` + `convert_text.py`）：

```python
from rkllm.api.rkllm import RKLLM
m = RKLLM()
m.load_huggingface("Qwen3.5-4B-text", device="cpu", dtype="float32")
m.build(do_quantization=True, optimization_level=1, quantized_dtype="w8a8",
        quantized_algorithm="normal", target_platform="rk3588",
        num_npu_core=3, max_context=16384)
m.export_rkllm("Qwen3.5-4B-w8a8-rk3588-16k.rkllm")
```

## 交付内容

```
rk3588-qwen3.5-4b/
├── model/Qwen3.5-4B-w8a8-rk3588-16k.rkllm
├── runtime/lib/librkllmrt.so              aarch64, RKLLM Runtime 1.3.1
├── runtime/include/rkllm.h
├── demo/
│   ├── llm_demo                           交互式 demo
│   ├── bench / bench2                     benchmark（bench2 从 RUN_FINISH 取 perf）
│   └── src/
├── server/
│   ├── flask_server.py                    RKLLM HTTP 后端（8080）
│   ├── qwen35-rkllm.service
│   └── qwen35-openai.service              OpenAI 兼容层（8090）
├── test/                                  短问答 / 4K / 15K prompt
├── fix_freq_rk3588.sh
├── bench_all.sh
├── deploy.sh
└── run.sh
```

## 板端部署（已完成）

板子：Armbian 13 / kernel 6.1.157-rk3588-flippy / RKNPU 0.9.8 / 16 GB，IP `192.168.100.164`。
已锁频：NPU 1 GHz、CPU 4 核 2.35 GHz、DDR 2112 MHz。

```bash
cd /home/mist/rk3588-qwen3.5-4b
./run.sh 2048          # 交互式
./bench_all.sh         # 基准测试
sudo bash fix_freq_rk3588.sh   # 需要 root；服务以 root 运行，启动时会自动执行，无需手动
sudo bash deploy.sh    # 安装/启用 systemd 服务（需 root）
```

服务：

| 服务 | 作用 | 端口 | 状态 |
|---|---|---|---|
| `qwen35-rkllm.service` | 后端，加载模型（16K、w8a8） | 8080 | enabled / active |
| `qwen35-openai.service` | OpenAI 兼容接口 | 8090 | enabled / active |

调用（UTF-8；Windows 的 cmd/Git Bash 直接传中文可能是 GBK，会报 utf-8 解码错误）：

```bash
curl http://192.168.100.164:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-4b","messages":[{"role":"user","content":"你好"}],"max_tokens":64}'
```

`max_context_len` 必须传 16384（与转换时一致）；传更大运行时会报
`Max_context[...] must be less than the model's max_context_limit[16384]`。

## 板端实测

环境同上，已锁频，runtime 1.3.1，`bench2`（temperature=0，top_k=1）。

| 测试 | prompt tokens | prefill | prefill tok/s | 生成 tokens | decode | decode tok/s | 峰值内存 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 短问答（自我介绍） | 17 | 0.75 s | 22.53 | 46 | 7.96 s | 5.78 | 5257 MB |
| 4K 召回 | 4,018 | 75.3 s | 53.37 | 9 | 1.96 s | 4.59 | 5260 MB |
| 15.5K 召回 | 15,518 | 653.5 s | 23.74 | 9 | 3.42 s | 2.63 | 5305 MB |
| 15.5K 长回答 | 15,502 | 656.5 s | 23.61 | 129 | 49.6 s | 2.60 | 5305 MB |

- 模型初始化约 4.6 s，服务常驻内存约 5.3 GB（16 GB 板余量充足）。
- 上下文召回：开头埋 `BLUE-FALCON-7391`，4K 和 15.5K 都准确答出；15.5K 长回答输出了连贯的 129 词
  Rayleigh scattering 解释。
- 速度与旧 Qwen3.8-4B（w8a8）几乎一致：短上下文 decode 5.78 vs 5.76 tok/s，15K prefill 23.74 vs 23.44 tok/s。
  decode 的瓶颈仍是 5.2 GB 权重的内存带宽；4-bit 能接近翻倍，但本平台不支持。
- 16K 上限由运行时强制，转换时写死 16384。

## 与旧 Qwen3.8-4B 的关系

旧模型 `qwen38-rkllm` / `qwen38-openai` 已停止并取消开机自启，文件仍在
`/home/mist/rk3588-qwen3.8-4b`。回退：

```bash
sudo systemctl disable --now qwen35-rkllm qwen35-openai
sudo systemctl enable --now qwen38-rkllm qwen38-openai
```
