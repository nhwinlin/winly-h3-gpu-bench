# winly-h3-gpu-bench

双 RTX 3090 + NVLink 上跑 MiniMax H3（ComfyUI），四种双卡并行方案的横向实测：
**buqi（Ulysses SP）**、**raylight（xDiT Ulysses）**、**xDiT（Ring）**、**ComfyUI-MultiGPU（DisTorch2 拆模块）**。
含基准脚本、实测数据、样片对比图与调参日志。

## 硬件与软件基线

| 项 | 值 |
|---|---|
| GPU | RTX 3090 ×2（七彩虹 iGame 水神 Neptune，改全覆盖分体水冷含背板显存） |
| VBIOS | 均刷七彩虹九段 `94.02.59.00.96`（默认 420W / 上限 500W），双卡 `-pl 500` |
| NVLink | Link0 + Link3 各 14.06 GB/s，单向 28.1 / 双向 56.2 GB/s（`topo NV2`） |
| 平台 | ASUS ROG STRIX Z590-E / i9-10900K / 16 条 PCIe 3.0 lane → 双卡 x8+x8 |
| 系统 | Ubuntu 24.04.3，驱动 620.73.04，Xorg + GNOME |
| ComfyUI | 0.47.0（HEAD 5732bd4），venv213：torch 2.13.0+cu130 / torchvision 0.28.0 |
| 显存 | 超频 +3000（11001 MHz / 949 GB/s），systemd 开机自动应用 |

## 实测结果（832×480，4 步，`simple` 调度，fp8_scaled 权重）

| 模式 | 并行方式 | 124 帧 | 175 帧 | GPU1 是否真参与 |
|---|---|---|---|---|
| **buqi** | Ulysses SP（56 头分 2 卡） | **50.0 s** | **60.0 s** | ✅ 22.5 / 20.8 GB |
| raylight | xDiT Ulysses=2 / ring=1 | 65.0 s | 80.1 s | ✅ |
| xdit | xDiT Ring=2 / ulysses=1 | 65.0 s | 75.1 s | ✅ |
| multi gpu | DisTorch2 | 55.1 s | 75.0 s | ❌ 22.2 GB / 274 MB |

完整数据见 [`bench/results.csv`](bench/results.csv)。样片：`buqi_*_simple_*`、`raylight_*`、`xdit_*`、`multigpu_*_simple_*`。

## 结论

1. **buqi 最快，且是真正在双卡上算的**（Ulysses 把 56 个注意力头切两半，两卡显存都吃满）。
2. **raylight 与 xdit 耗时几乎打平**（124 帧都是 65.0 s）：底层同为 xDiT，只是 Ulysses / Ring 切分方式不同；
   在这个 5 秒级短片序列长度下，all-to-all 与环形 P2P 拉不开差距。
3. **ComfyUI-MultiGPU / DisTorch2 对 H3 无效**：分配串确实进日志
   （`[MultiGPU DisTorch V2] Full allocation string: cuda:0,9gb;cuda:1,11gb;cpu,*#cuda:0;8.0;cuda:1`），
   但没有任何逐 block 分配动作 —— H3 走自定量化 ops 的加载路径，绕开了 patcher 钩子，
   21 GB 权重全压在 cuda:0，GPU1 全程空转。55.1 s 只能算单卡基准线。
4. **HyperFlow 的 sigma 表不能套到 fp8 权重**：`HyperFlowSigmas`（4 步蒸馏表）只对
   `hyperflow_flash_int8_convrot` 有效；套到 `hyperflow_flash_fp8_scaled` 上直接出彩色噪点。
   历史上 buqi 的“成功”数据就是这么来的污片。换 `BasicScheduler(simple, 4)` 后立刻正常。
5. 4 步 `simple` 是在未蒸馏模型上硬砍步数，画面偏软、有水彩感，适合比吞吐，不适合当成品。

## 超频与 VBIOS（摘要）

| 项 | 结果 |
|---|---|
| VBIOS | 双卡刷七彩虹九段 `94.02.59.00.96`（Boost 1860 / 默认 420W / 上限 500W） |
| bf16 8192³ | 122.7 → **135.5 TFLOPS（+10.5%）** |
| 满载实测 | 443 W / 1695 MHz / 52 ℃ |
| 显存 | +3000 → 11001 MHz / 949 GB/s（300s 压测 PASS）；+3500 崩卡（Xid 120/154） |
| NVLink | `NCCL_MIN_NCHANNELS=8` + `NCCL_MAX_NCHANNELS=16` 有效（+2~3%）；LL128 为负优化 |

细节、命令、踩坑清单见 [`docs/tuning-log.md`](docs/tuning-log.md)。

## 复现

```bash
bash scripts/restart_comfyui.sh                     # 起 ComfyUI（venv213，带 NCCL 调优）

python bench/bench_all.py mode=buqi     frames=124 sigma=simple tag=buqi_124_simple
python bench/bench_ray.py mode=raylight frames=124                  tag=raylight_124   # Ulysses
python bench/bench_ray.py mode=xdit     frames=124                  tag=xdit_124       # Ring
python bench/bench_all.py mode=distorch frames=124 sigma=simple tag=multigpu_124_simple \
       alloc="cuda:0,9gb;cuda:1,11gb;cpu,*"

python bench/contact_sheet.py "/media/winly/新加卷/ComfyUI/output/bench" /tmp/bench_grid.png
```

两个踩坑点：

- raylight 必须用 `XFuserSamplerCustomAdvanced` + `RayBasicGuider` + `RayBasicScheduler`，末尾接普通 `VAEDecode`；
  用 `XFuserKSamplerAdvanced` + `RayVAEDecodeDistributed` 会报
  `Distributed temporal decode requires a 5D video latent`（sampler 吐的是 nested tensor）。
- `RayBasicScheduler` 只吃内置 scheduler 枚举，塞不进自定义 sigma。

## 目录

```
bench/bench_all.py        buqi / MultiGPU / DisTorch2 通用基准器（simple | hyperflow sigma）
bench/bench_ray.py        raylight / xDiT 基准器（Ulysses 与 Ring 两种切法）
bench/contact_sheet.py    样片抽帧拼对比图
bench/results.csv         四模式 × 两尺寸实测数据
scripts/gpu_mem_offset.py 显存 VF offset（+3000）
scripts/nccl_bench.py     NVLink all_reduce 带宽基准
scripts/nccl_matrix.sh    NVLink 调参矩阵（4 尺寸 × 4 参数）
scripts/restart_comfyui.sh 重启 ComfyUI / 释放显存
scripts/systemd/          两个开机自应用单元（500W 功耗墙 + 显存 +3000）
docs/tuning-log.md        BIOS 刷写、显存超频曲线、NVLink 矩阵、踩坑清单
```
