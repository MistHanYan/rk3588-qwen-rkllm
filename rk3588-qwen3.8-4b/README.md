# Qwen3.8-4B → RK3588 NPU（RKLLM，16K 上下文）

将 `empero-ai/Qwen3.8-4B-Distill-GGUF` 对应的 Qwen3.8-4B 权重转换为 RK3588 NPU 可运行的 RKLLM 格式，`max_context` 在转换时固定为 **16384**。

## 交付内容

```
rk3588-qwen3.8-4b/
├── model/
│   └── Qwen3.8-4B-w8a8-rk3588-16k.rkllm   5.20 GB  SHA256 e52818a7…b65ed7d
├── runtime/
│   ├── lib/librkllmrt.so                  aarch64, RKLLM Runtime 1.3.1
│   └── include/rkllm.h                    板端 C API 头文件
├── demo/
│   ├── llm_demo                           aarch64 预编译（glibc ≥ 2.17）
│   └── src/llm_demo.cpp + CMakeLists.txt
├── fix_freq_rk3588.sh                     定频脚本（需 root）
├── run.sh                                 一键启动脚本
└── README.md
```

> 模型文件不进 git：私有仓库的 Release `qwen3.8-4b-w8a8-rk3588-16k` 提供 3 个 <2 GiB 分片、
> `SHA256SUMS` 与 `join.sh`。全部下载后执行 `sh join.sh` 合并并校验，产出的文件名与上表一致。

## 转换参数

| 项 | 值 |
|---|---|
| 工具链 | rkllm-toolkit 1.3.1（Python 3.11，x86_64 Linux/WSL） |
| 目标平台 | `rk3588`，`num_npu_core=3` |
| 量化 | `w8a8`，`optimization_level=1`，`quantized_algorithm=normal` |
| 上下文 | `max_context=16384`（工具链上限，必须是 32 的倍数） |
| 源权重 | `empero-ai/Qwen3.8-4B` BF16（9.32 GB，LFS SHA256 校验通过） |
| 源 GGUF | `Qwen3.8-4B-BF16.gguf`（8.67 GB，仓库 SHA256SUMS 校验通过） |
| 模型结构 | Qwen3.5 混合架构：32 层，每 4 层 1 层全注意力，其余 Gated DeltaNet；16 头 / 4 KV 头 / head_dim 256；词表 248320 |

转换时从 VL checkpoint 中抽出纯文本部分（`model.language_model.*`），丢弃 `model.visual.*` 与 1 层 MTP；`.rkllm` 为文本 LLM，视觉塔不包含在内。权重数值未做二次量化损失之外的改动（源为 BF16）。

## 板端部署

```bash
adb push rk3588-qwen3.8-4b /data/
adb shell
cd /data/rk3588-qwen3.8-4b
chmod +x run.sh demo/llm_demo fix_freq_rk3588.sh
export LD_LIBRARY_PATH=./runtime/lib:$LD_LIBRARY_PATH
sh fix_freq_rk3588.sh          # 可选，需要 root，锁定 NPU/CPU 频率
./demo/llm_demo ./model/Qwen3.8-4B-w8a8-rk3588-16k.rkllm 2048 16384
```

或直接：

```bash
./run.sh 2048
```

参数含义：`llm_demo <模型> <max_new_tokens> <max_context_len>`。

- **`max_context_len` 必须传 16384**，与转换时的 `max_context` 一致；传更大不会被支持（工具链上限就是 16K），传小则实际可用上下文相应变小。
- `max_new_tokens` 按需设置，例如 2048 / 4096。

## 内存与兼容性

- 板子 16GB 内存：模型权重约 5.2GB，16K 全注意力的 KV cache 约 0.5GB（8 层 × 4 KV 头 × 256 dim × 16384 × 2B），加上运行时开销总计约 6–7GB，余量充足。
- 运行时必须是 **RKLLM Runtime ≥ 1.3.1**（Qwen3.5 从 1.3.0 开始支持，1.3.1 新增线性注意力 cache 复用）。请使用包内 `librkllmrt.so`，不要混用旧版。
- 需要板端内核已启用 RKNPU 驱动；`librkllmrt.so` 为 aarch64 动态库，依赖 `libstdc++.so.6`。
- `llm_demo` 使用 Arm GNU 10.2 工具链编译，最低 glibc 2.17，Debian/Ubuntu 系均可运行。

## 板端实测（RK3588 / 16GB，当前 IP 192.168.100.164）

测试环境：Armbian 13（Debian 13）/ kernel 6.1.157-rk3588-flippy / RKNPU 0.9.8 / 16GB 内存；已运行 `fix_freq_rk3588.sh` 锁定 NPU 1GHz、CPU 2.35GHz、DDR 2112MHz；runtime 1.3.1（包内 `librkllmrt.so` 与板端 `/opt/AiModel/rkllm/librkllmrt.so` SHA256 相同）。

| 测试 | prompt tokens | prefill | prefill tok/s | 生成 tokens | decode | decode tok/s | 峰值内存 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 短问答（17 token 提问） | 17 | 0.75 s | 22.68 | 35 | 6.07 s | 5.76 | 5257 MB |
| 4K 上下文召回 | 4,018 | 74.8 s | 53.74 | 9 | 2.03 s | 4.43 | 5260 MB |
| 15.5K 上下文召回 | 15,518 | 662.0 s | 23.44 | 9 | 3.60 s | 2.50 | 5305 MB |
| 15.5K 上下文长回答 | 15,502 | 661.7 s | 23.43 | 168 | 67.0 s | 2.51 | 5306 MB |

- 模型初始化约 4.2–5.6 s，峰值内存约 5.3 GB（16GB 板余量充足）。
- 上下文召回：在 4K 和 15.5K prompt 的开头埋入 `BLUE-FALCON-7391`，末尾提问，两种长度均准确答出；15.5K 长回答测试还输出了连贯的 120 词解释。
- **16K 上限被运行时强制**：以 `max_context_len=32768` 初始化会直接报错 `Max_context[32768] must be less than the model's max_context_limit[16384]`；传 16384 正常。
- 速度特征：prefill 在 4K 时约 54 tok/s、15K 时降到约 23 tok/s（注意力随长度增长）；decode 从短上下文的 5.8 tok/s 降到 16K 时的 2.5 tok/s，属于 w8a8 权重 + KV cache 的内存带宽瓶颈。若更看重速度，可用 `w4a16_g128` 重转（权重约 2.7GB，decode 预计接近翻倍，质量略降）。

## 开机自启动（systemd）

已创建两个独立服务，不改动厂商原有的 `rkllm.service` / `rkllm-openai.service`：

| 服务 | 作用 | 端口 |
|---|---|---|
| `qwen38-rkllm.service` | 后端，加载模型（16K、w8a8） | 8080 |
| `qwen38-openai.service` | OpenAI 兼容接口，代理到后端 | 8090 |

```bash
# 状态 / 日志
systemctl status qwen38-rkllm qwen38-openai
journalctl -u qwen38-rkllm -f

# 启停 / 取消开机自启
sudo systemctl restart qwen38-rkllm qwen38-openai
sudo systemctl disable --now qwen38-rkllm qwen38-openai

# 调用（OpenAI 格式）
curl http://192.168.100.164:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-4b","messages":[{"role":"user","content":"你好"}],"max_tokens":64}'
```

服务文件位于 `server/qwen38-rkllm.service`、`server/qwen38-openai.service`。后端 `flask_server.py` 已做两处适配：

- `max_context_len` 从写死 4096 改为读 `RKLLM_MAX_CONTEXT`（服务里设为 16384）；
- 修复 1.3.1 ABI：`rkllm_init` 第三参数应为 `RKLLMCallback*` 结构体指针（原脚本直接传函数指针，推理时 SIGSEGV）；`c_char_p` 字段改为直接赋 bytes；初始化失败改为 `exit(1)` 以便 systemd 自动重试。

`RKLLM_FIX_FREQ=1` 会在启动时锁定 NPU/CPU/DDR 频率（与实测条件一致）；若想待机降温，改成 `0` 并重启服务。

**开机自启已验证**：断电上电后两个服务自动启动，模型约 11–15 秒加载完成并开始监听 8080/8090。板子 IP 由 DHCP 分配（重启后从 .218 变为 .164），如需固定访问建议在路由器做 DHCP 保留或给板子配静态 IP。

> 注意：本板执行 `reboot` 后曾出现无法回到网络的情况（需物理断电再上电），与模型服务无关；远程重启请谨慎。

## 复现 / 重新转换

原始转换脚本（WSL/Linux，需 rkllm-toolkit 1.3.1）：

```python
from rkllm.api.rkllm import RKLLM
m = RKLLM()
m.load_huggingface("Qwen3.8-4B-text", device="cpu", dtype="float32")
m.build(do_quantization=True, optimization_level=1, quantized_dtype="w8a8",
        quantized_algorithm="normal", target_platform="rk3588",
        num_npu_core=3, max_context=16384)
m.export_rkllm("Qwen3.8-4B-w8a8-rk3588-16k.rkllm")
```

注意：rkllm-toolkit 1.3.1 的 **GGUF 加载器不支持 `qwen35` 架构**（只认 llama/qwen/qwen2/qwen3 等），因此不能直接用 GGUF 转换；本包改用同仓库原版 HF BF16 权重转换，数值等价。若需要更小体积（8GB 板子），把 `quantized_dtype` 换成 `w4a16_g128` 重新导出即可。

## 校验

```
e52818a740adb80f894316222b19a2c3d39b4460bba42a44047219f72b65ed7d  Qwen3.8-4B-w8a8-rk3588-16k.rkllm
```
