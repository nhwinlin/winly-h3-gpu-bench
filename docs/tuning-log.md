# 调参日志 · 2026-12-09

硬件基线：ASUS ROG STRIX Z590-E / i9-10900K / 双 RTX 3090（iGame 水神 Neptune，已改全覆盖分体水冷，含背板显存）
/ 1600W 电源 / Ubuntu 24.04.3 / 驱动 620.73.04 / 主板仅 16 条 PCIe 3.0 lane，双卡 x8+x8。

---

## 1. VBIOS：刷七彩虹九段（提高功耗墙）

原厂水神卡功耗墙 350W / 370W 两档，目标 500W。

- 两卡均刷 `94.02.59.00.96`（Boost 1860 / 默认 420W / 上限 500W / Subsystem 均 7377,1101）
- bf16 8192³ 实测算力：**122.7 → 135.5 TFLOPS（+10.5%）**
- 实测功耗 443W / 1695MHz / 52℃
- 回滚备份：`gpu_1_stock.rom`、`gpu_2_stock.rom`；九段 ROM `kudan_94.02.59.00.96.rom`；工具 `nvflash`
- 持久化：`nvidia-powerlimit.service`（`-pl 500 -pm 1`，已 enabled）

## 2. 显存超频（+3000 已采用）

唯一可用接口是 NVML `nvmlDeviceSetMemClkVfOffset`（消费卡不暴露 `nvidia-smi --lock-memory-clocks`）。
脚本 `scripts/gpu_mem_offset.py`，systemd 开机自动应用：

| offset | 显存时钟 | 带宽 | 结论 |
|---|---|---|---|
| 0 | 9751 MHz | 823 GB/s | 基线 |
| +1000 | 10251 | 866 | 可用 |
| +2000 | 10501 | 907 | 可用 |
| +2500 | 10751 | 929 | 可用 |
| **+3000** | **11001** | **949** | **采用**（300s 压测 PASS） |
| +3500 | 11251 | — | 直接崩（GPU1 Xid 120 + Xid 154，掉卡，需硬断电） |

## 3. NVLink 调参（实测矩阵）

`NCCL_DEBUG=INFO` 确认 8 条通道全部 `via P2P/CUMEM`，无降级；
`NVLS multicast support is not available` —— 3090 无 NVSwitch。

| 消息 | 基线 | +通道 8/16 | +LL128 | +Simple |
|---|---|---|---|---|
| 512MB | 23.45 | **23.73** | 负优化 | 同默认 |
| 128MB | 22.84 | **23.45** | 负优化 | 同默认 |
| 64MB | 22.45 | **23.15** | 负优化 | 同默认 |
| 32MB | 21.93 | **22.59** | 负优化 | 同默认 |

结论：**只保留 `NCCL_MIN_NCHANNELS=8` + `NCCL_MAX_NCHANNELS=16`（+2~3%）**，
`NCCL_PROTO=LL128` 是负优化（−2~6%），不要用。已写入 `~/.bashrc` 与 ComfyUI 启动脚本。

注意：显存带宽压测（`mem_stress.py`）会把 NCCL 从 23.6 拉到 21.4，测 NCCL 前必须确认没有压测在跑。

## 4. 监控

- 自建 Web 面板 `sysmon/server.py`（0.0.0.0:9000）+ Chrome kiosk 启动器
- GPU Hot（1312）、显存温度走 MMIO 的 `gddr6-temp` + `gddr6-exporter`（127.0.0.1:9200）、`vramtemp` 读 metrics.txt
- Netdata 已 `disable --now`（浏览器自动恢复会话会误开 127.0.0.1:19999）

## 5. 踩过的坑（勿重复）

1. `nvidia-smi --lock-memory-clocks` 消费卡不生效；`--applications-clocks` 已 deprecated
2. Coolbits 写 `/etc/X11/xorg.conf.d/` 会把 X 输出断成 8×8（该目录已清空）
3. `nvidia-smi -r` GeForce 不支持；FLR 后 `pci rescan` 驱动不重绑
4. rmmod `nvidia_drm/nvidia_modeset/nvidia` 被 persistenced/uvm/drm 占用，失败
5. 远程 `systemctl reboot` 被系统策略硬拦
6. NVLS / SHARP 需要 NVSwitch，3090 没有
7. `torchaudio==2.13.0+cu130` 在 PyTorch cu130 索引不存在（最高 2.11.0+cu130）。
   现用打补丁的方式让 torchaudio 跳过 CUDA 版本校验（`torchaudio/_extension/utils.py`）
8. **int8_convrot 与 SP 要看是哪种**：普通预量化 `pruned_int8_convrot` + `weight_dtype=default`
   **可以**正常吃 buqi SP（2026-12-10 已在 ref2va + ref2v Turbo LoRA 上验证）；
   但 HyperFlow 整模型（W8A8 INT8 + low-rank）的 `qkv_proj.weight` 为 None，
   `cast_bias_weight` 会报 AttributeError，走不通。详见 [`docs/hyperflow-buqi-incompat.md`](hyperflow-buqi-incompat.md)
9. buqi 依赖的 ComfyUI commit `8d534945` 在本仓库不存在；当前版本反而更新（用 `grids` 而非 `shifts`）
   → `comfy/ldm/minimax/model.py` 的 `FinalLayer.forward` 签名尾部补 `, shifts=None` 即兼容

## 6. 2026-12-10 夜间：ref2v 生产链路提速（buqi SP + 3 步蒸馏）

完整报告见 [`nightly-2026-12-10.md`](nightly-2026-12-10.md)。要点：

| 开关/变更 | 效果 |
|---|---|
| `--fp16-vae` | 视频 VAE 解码 ~26 s → ~12.5 s / 240 帧，像素与 fp32 一致 |
| `344 cache_mode=Auto → Off` | Auto 是磁盘回写，反而多花 ~14 s；生产固定 Off |
| 步数 4 → 3 | 画质基本无损，每段约省 5 s；2 步画质不合格 |
| 分块变大（2 × 10s 代替 3 × 5s） | TE 是每段各编一次，段数少就省；20 s / 2×10s 达到 4.05 秒/秒视频 |

同 20 秒片：旧最优 4 步 + cache Auto + fp32 VAE ≈ 143 s → 现在 **81.1 s（1.77×）**。

另一个必须记住的：**chunks ≥ 4 卡死**（NCCL 自旋、功耗仅 ~155W），2026-12-10 深夜用 5 组用例
（4×5s、4×10s、6×5s、fp32 VAE + cache Auto、chunks 与 timeline 段数不匹配）逐一打，**全部跑通、已不复现**，
详见 [`decode-and-chunks-2026-12-10.md`](decode-and-chunks-2026-12-10.md)。但 SP 真卡死时仍不要 `kill -9`，
会把消费卡 CUDA 上下文打成 locked（`GPU is probably locked!`），只能重启整机。

另：每条 20 s 样品占 20 GB 权重会**每个 chunk 重新 staged 一次**，所以同样 20 s 片，
2×10s 是 80.24 s、4×5s 是 105.1 s。**生产口径按 10 秒一段切。**
