# RK3588 NPU 大模型部署 — Huihui-Qwen3-8B-abliterated-v2

> 迁移说明（2026-12-10）：本目录已整体迁入 GitHub 项目 `rk3588-qwen-rkllm` 的
> `rk3588-qwen3-8b-abliterated/`，模型以 5 个 <2 GiB 分片发布在 Release
> `qwen3-8b-abliterated-w8a8-rk3588-4k`（附 `join.sh` 与 `SHA256SUMS`）。
> 下文中的 `/vol1/...` 路径与部署记录是迁移前在 NAS 上的原始状态。

位置：`存储空间1 (/vol1) → /vol1/1000/emmc/AiModel/rkllm/`
SMB 路径：`\\192.168.100.136\emmc\AiModel\rkllm\`

## 这台机器的实测前提（不要照搬网上的 RK3588 教程）

| 项 | 实测值 |
|---|---|
| 板子 | Telpo V15B（RK3588，3 核 NPU，6 TOPS） |
| 系统 | 已不是厂商 Debian11/5.10 镜像。现为 Debian 12 + **fnOS**，内核 `6.18.18.c1202-trim` |
| NPU 驱动 | `rknpu v0.9.8`（已加载，`/sys/kernel/debug/rknpu/` 可用），设备走 DRM（无 `/dev/rknpu`） |
| RKNN 运行库 | 系统里已有 `/usr/lib/librknnrt.so` = **2.3.2 (2025-04-09)** |
| RKLLM 运行库 | 原本**没有**，本次随模型带在 `server/lib/librkllmrt.so`（1.2.3，未写入 /usr/lib） |
| 内存 | 15GiB（模型可用余量约 12-13GB） |
| 存储空间1 | `/vol1` = 205G，剩 187G；`/vol2` 是 3.7T 数据盘；系统根在 eMMC `mmcblk0p2` 28G |
| NPU 占用 | 部署时三核 0%，但 fnOS 的人脸识别/智能识别应用会用 NPU，同时跑会争用 |

## 目录内容

```
rkllm/
  <model>.rkllm          # 转换后的 NPU 模型（W8A8）
  server/                # 官方 rkllm_server_demo（已打补丁，见下）
    flask_server.py      # HTTP 推理服务，端口 8080，接口 POST /rkllm_chat
    lib/librkllmrt.so
    build/
  venv/                  # python 虚拟环境（flask 2.2.2 + Werkzeug 2.2.2）
  logs/server.log
  smoke.sh               # 预检 + 单次推理，不会常驻
  model.md5
```

## 启动 / 停止

服务单元 `/etc/systemd/system/rkllm.service` 已安装但**默认 disabled，不会开机自启**，
因为加载模型要吃掉约 10-11GB 内存，会让 OOM killer 有概率波及 NAS 本身的服务。

```bash
sudo systemctl start rkllm        # 手动启动（首次加载可能要几分钟）
sudo systemctl status rkllm
journalctl -u rkllm -f            # 或看 logs/server.log
sudo systemctl stop rkllm
sudo systemctl enable rkllm       # 确认稳定后再考虑开机自启
```

调用：

```bash
curl -s http://127.0.0.1:8080/rkllm_chat -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"你好，你是谁"}]}'
```

不想常驻时用单次推理更快：

```bash
sudo bash /vol1/1000/emmc/AiModel/rkllm/smoke.sh
```

## 我改过的两处系统状态

1. **`flask_server.py` 的锁频率改成默认关闭。** 原版启动时无条件执行 `sudo bash fix_freq_rk3588.sh`，
   会把 NPU 钉在 1GHz、三个 CPU cluster 钉在最高频并设为 userspace governor，同时禁用 cpuidle。
   对跑基准测试合理，对一台 24 小时待机的 NAS 不合适（功耗和温度常驻上限）。
   需要跑分时执行 `export RKLLM_FIX_FREQ=1`（systemd 单元里已留该环境变量，默认 0）。

2. **给 `mist` 建了 `/home/mist`。** 之前该用户的 home 目录不存在，每次 SSH 都会
   `Could not chdir to home directory`，且无法写入 `~/.ssh/authorized_keys`。
   现在装了本机的公钥，可以免密 SSH。

另外在 NAS 上 `apt` 装了 `python3-venv`、`cmake`、`g++`、`make`；在 `/opt/rknn-llm` 放了
rknn-llm v1.2.3 源码（780MB），并在其上编译了 `llm_demo`。

## 模型是怎么来的

- 权重：`huihui-ai/Huihui-Qwen3-8B-abliterated-v2`（bf16 safetensors，16.38GB，无自定义代码）
  选它是因为它是**标准 `Qwen3ForCausalLM` 架构**，config.json 无任何私有键，RKLLM 转换最稳；
  v2 还修了 v1 在 layer 0 上消融过度导致的乱码。
- 工具链：rknn-llm **release-v1.2.3**（选 1.2.3 而非 1.3.1，因为板端 rknpu 0.9.8 + librknnrt 2.3.2
  正好是 1.2.3 的配套版本）
- 转换参数：`quantized_dtype=w8a8, quantized_algorithm=normal, target_platform=rk3588,
  num_npu_core=3, max_context=4096, optimization_level=1`
- 校准集：官方 19 条 + 自补 15 条中英混合，共 34 条，全部套用了模型真实的 chat 模板

## 已知的硬限制（下次选模型前先看这里）

- **RK3588 的 NPU 只支持 W8A8**，没有 A16 通路（W4A16 是 RK3576/RK1828 才有）。
  所以 8B 的 `.rkllm` 就是约 9-10GB，这是体积下限，压不下去。
- **GGUF 不能直接上 NPU**。NPU 只吃 `.rkllm`；且 `load_gguf` 不接受 Q8_0（实测报
  `Not support GGMLQuantizationType: MOSTLY_Q8_0`），所以必须从 HF 权重转。
- **转换需要大内存**。RKLLM-Toolkit 在 `device='cpu'` 下会把 float16/bfloat16 静默降级成
  float32（日志有 `WARNING: The cpu device not support bfloat16! switch to float32!`），
  8B 的常驻内存实测 27.5GB。本机 32GB 是靠把 WSL 调到 30GB 才勉强跑通的。
- **Qwen3.5-9B 类模型风险更高**：需要 Toolkit 1.3.0+ 且 `load_gguf` 不支持 qwen35 架构，
  还是图文多模态 + hybrid DeltaNet，`DavidAU/...MTP-GGUF` 那种仓库全是 GGUF，根本无法直接转。
