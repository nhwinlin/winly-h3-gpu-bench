# 每段重新 staged 20 GB 权重：社区解法与行动方案（2026-12-11）

## 问题

同样 20 秒片：2×10 s = 80.24 s，4×5 s = 105.1 s。段数变多计算量其实下降，采样反而慢 15 s，
折算每多一段 ≈ **+7.6 s 纯 staging**。

证据：`/tmp/minimax_sp_worker1.log` 每十几秒一条
`Model MiniMaxH3 prepared for dynamic VRAM loading. 19995MB Staged. 208 patches attached.`；
启动日志 `Model storage policy: fast_disk=True paths=[.../minimax_h3_ref2va_pruned_int8_convrot.safetensors]`；
`Using async weight offloading with 2 streams`；`Enabled pinned memory 55401`（≈ 55 GB）。

`comfy/model_patcher.py` 那句只在 `log_key`（patches_uuid / allocated_size / num_patches / backup 长度 /
model_loaded_weight_memory）变化时才打 INFO，所以每段重复 INFO = core 层重新 staged，
不是 Continuum 节点单纯重建 patcher 的锅。

## 社区六条解法（Comfy-Org/ComfyUI）

| 开关 | 原理 | 代价 / 风险 | 对我们 |
|---|---|---|---|
| `--disable-dynamic-vram` | 退回 estimate-based 静态装载，不再每段重 stage | 静态分批可能 OOM；官方称该开关以后会移除 | **首选（D 方案）** |
| `--disable-fast-disk` | `comfy/storage.py` 的 `model_fast_disk()` 只看盘快不快，不看 RAM；开着时 `comfy/ops.py` 跳过 pin，没驻留显存的权重每步从 safetensors 重读 | 占内存（本机 55 GB pinned 够） | D 失败后的第二选择 |
| `--async-offload 1` | 每条 offload 流各长一份最大 cast 权重缓冲（H3 int8 块 424 MB），单流省一份 | 模型能全装时步骤慢 10–13 % | 第三顺位 |
| `--disable-nvml-pressure` | NVML 压力判定会把 Xorg / 浏览器占用算进去，误驱逐 | 影响小 | 微调 |
| `/free`（unload_models + free_memory） | 同进程连跑会 3–4× 变慢 | 无 | 批量出片时每条之间调一次 |
| `--high-ram` | 强制 pin | 和 `--cache-ram` 互斥，会锁 cache_classic | 不用 |

### 关键上游证据

- **#16415** 高 RAM 机器被 fast_disk 拖累：RTX 5090 32 GB + 192 GB RAM，MiniMax H3 ref2va bf16（38 GB）
  + Qwen3-VL 32B（49 GB），从 ~36 s/it 掉到 50–90 s/it，GPU 99 % 但只有 49 ℃、SSD 满载；
  每个 prompt 第 1 步都有 1–2 分钟 `Model Initializing`。
  https://github.com/Comfy-Org/ComfyUI/issues/16415
- **#17968** fast_disk 只按盘型自动开、完全不看 RAM；13–20 GB 模型初始化 3–5 分钟 vs
  `--disable-fast-disk` 的 3–5 秒。https://github.com/Comfy-Org/ComfyUI/issues/17968
- **#17702 / #17902** 双 offload 流各长 424 MB cast buffer，吃掉驻留显存 → 每步 stream 更多权重；
  `--async-offload 1` 可解。https://github.com/Comfy-Org/ComfyUI/issues/17702
- **#18086** MiniMax H3 + 24 GB：动态显存把 TE 钉在 GPU、DiT 被整块 offload；
  `--disable-dynamic-vram` 是官方 workaround。https://github.com/Comfy-Org/ComfyUI/issues/18086
- **#16502** 同进程连跑变慢 3–4×，`/free` 恢复。https://github.com/Comfy-Org/ComfyUI/issues/16502

## 选定：D 方案（`--disable-dynamic-vram`）

不改 Continuum 代码，只在启动参数上关掉 Dynamic VRAM。理由：

1. 直接命中根因（staging 是 dynamic VRAM 的行为），不是绕过现象；
2. 同时把 `fast_disk` 的磁盘流式路径一并甩掉；
3. 一行参数，随时可回滚。

风险：20 GB 权重 + 4 GB 余量（24 GB 卡）很紧，静态分批可能 OOM；
D 走 legacy `ModelPatcher`，buqi 的 `sp_patches.py` 是否依赖 `ModelPatcherDynamic` 未验证 ——
**启动日志必须确认 `sequence parallel enabled` 还在。**

## 执行顺序

```bash
cp /tmp/start_sp_fp16vae.sh /tmp/start_sp_nodyn.sh
# 只加一个参数，其余（--fp16-vae / NCCL 四参数 / MINIMAX_SP_DEVICES=0,1）不动
# --disable-dynamic-vram
bash /tmp/start_sp_nodyn.sh

grep -c "prepared for dynamic VRAM loading" /tmp/minimax_sp_worker*.log   # 期望 0~1
grep "sequence parallel enabled" /tmp/comfyui213.log | tail -1            # 必须在
grep "Model storage policy" /tmp/comfyui213.log                          # 应不再出现
grep "Using async weight offloading" /tmp/comfyui213.log | tail -1         # 应不再出现

cd /tmp && /home/winly/venv213/bin/python /tmp/bench_ref2v.py tag=d2x10 steps=3 \
  chunks=2 chunk_sec=10.0 cache=Off lora=minimax_h3_ref2v_turbo_4step_v0.1_comfyui_resized_avg_rank_21_bf16.safetensors
cd /tmp && /home/winly/venv213/bin/python /tmp/bench_ref2v.py tag=d4x5 steps=3 \
  chunks=4 chunk_sec=5.0 cache=Off lora=minimax_h3_ref2v_turbo_4step_v0.1_comfyui_resized_avg_rank_21_bf16.safetensors
```

判据：staging 条数 N → 0~1；4×5 s 从 105.1 s 降到 ≤ 75 s；2×10 s 不掉速（≤ 82 s）；SP 仍启用。

退路：OOM → D + `--disable-fast-disk` 同开（权重 pin 进内存，55 GB 预算装得下两份 20 GB）；
SP 没启起来 → 放弃 D，改 A 组 `--disable-fast-disk` 单独跑；两条都掉速 → staging 不是主因，
回头查 Continuum 分段循环里的 patcher 重建。
