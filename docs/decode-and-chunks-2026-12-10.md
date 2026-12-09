# 2026-12-10 深夜：解码与分块三项实测（三负结果 + 一条更正）

承接 [`nightly-2026-12-10.md`](nightly-2026-12-10.md)。当夜把 20 s 片押到 81.1 s 后，按顺序推进三项后续优化：
解码双卡并行、TE 合并批编码、定位 `chunks >= 4` 卡死。结果：前两项要么无收益要么直接崩机，
第三项在当前栈上**已经复现不出来**，需要更正当晚记录。

同时挖到一个比“卡死”更值钱的确定开销：**每个 chunk 都会把 20 GB 权重重新 staged 一次**。

---

## 0. 结论速览

| 项 | 预期 | 实测 | 结论 |
|---|---|---|---|
| ① 解码双卡并行 | 20 s 片 81 → ~70 s | 四种做法全部 0 收益，其中两种直接崩进程 | 放弃 |
| ② TE 合并批编码 | 每段省 ~8 s | 两段合并前向最多省 **~3.0 s（≈4%）** | 暂缓 |
| ③ `chunks >= 4` 卡死 | 定位 collective 死锁 | 5 组用例全部跑通，**一次都没复现** | 记录作废 |
| ④ 每段重装载 | — | 每多一段 ≈ +7.6 s 纯 staging | 新的主线 |

---

## 1. 项①：解码双卡并行 —— 走不通

### 1.1 先上真账（关键：解码是整段一次前向，不是分块）

在 `comfy/sd.py` 的 `VAE.decode` 里按行插 `H3_VAE_DBG=1` 门控日志，打印 `device / latent shape / free / batch / iters`：

```
[VAE_DBG] dev=cuda:0 latent=(1, 24, 72, 26, 46) batch=33 iters=1
[VAE_DBG] dev=cuda:0 latent=(1, 24, 77, 26, 46) batch=33 iters=1
```

`batch=33 / iters=1` 说明分批作用在 batch 维（B=1），**从来不走切分**；解码对每段是整段一次前向。
“两段各 23 s 可以并起来”这个设想本身站不住。

### 1.2 显存预留（`H3_VAE_DECODE_MEM_GB`）

覆盖 `memory_used` 让 `load_models_gpu` 去驱逐 TE / UNet。设 20 GiB 后日志 `est=20.00GiB batch=1`，
解码仍是 **22.87 s**，总时长 89.63 s。→ 解码不是被显存/分块限住的，是纯吃单卡算力。

### 1.3 解码前卸载模型（`H3_DECODE_UNLOAD`）

`unload_all_models()` + `soft_empty_cache()` 只要 **0.13–0.16 s**，但解码 **23.54 s** 不变，
总时长反而 97.67 s（采样 64.41 s vs 对照 58.78 s，属冷/热态波动）。

### 1.4 真正的双 VAE 并行（`H3_DECODE_GPU2`）—— 两次崩进程

`decode_cache/nodes.py` 里用 `comfy.sd.VAE(sd=..., device=cuda:1)` 另建一份 video VAE，
`ThreadPoolExecutor` 两线程按 chunk 取模分卡。

| 尝试 | cuda:0 free | cuda:1 free | 结果 |
|---|---|---|---|
| 不卸载 | 2.65 GiB | 2.53 GiB | 4.6 GB 第二份 VAE 塞不进 → `RuntimeError: Inference tensors cannot be saved for backward` → `cudaErrorIllegalAddress`，进程死，两卡回落 11 MiB |
| 先 `unload_all_models()` | 22.86 GiB | 2.53 GiB | **cuda:1 那 ~21 GB 是 buqi SP 自己占的，comfy 收不回来** → 同样崩 |

`minimax_sp/sp_group.py` 里只有 `_GROUPS = {}`（第 36 行）与 key 冲突报错（409–416 行），
**没有任何 unload/offload/free 接口**；手工清 `_GROUPS` 要同时断开 patcher 引用，
且下次采样必须重装载（SPUNETLoader 热态 4.36–4.40 s、冷态更久），收益被吃掉。

### 1.5 替代方案：batch 合并解码（`H3_DECODE_STACK`）

两段 latent 沿 T 用末帧补齐到同长、在 batch 维拼成 `B=2` 一次解码：

```
[STACK] 520 chunks, T=[72, 77], frames/row=1, batch decode 22.84 s   (串行 23.02 s)
```

**完全打平**，且下游 `306` 报 `ValueError: decoded chunk counts do not match assembly_plan`
（输出被拍平成 `(B*T, H, W, C)` 后按 dim0 切成 520 行）。此路立即弃用，env 关掉后图恢复正常。

> 双卡解码的物理前提不成立：解码想上 cuda:1，必须先让 buqi 把 cuda:1 的 21 GB 让出来，
> 而 buqi 在采样前就要占住它。**结论：解码只能留在 cuda:0，这条路封死。**

---

## 2. 项②：TE 合并批编码 —— 只有 ~3 秒

### 2.1 真实预算（20 s 片 / 2×10 s / 3 步 / cache Off / fp16 VAE / 热态）

| 环节 | 耗时 |
|---|---|
| 采样 `312`（3 步 × 12.2 s/步） | 36.6 s |
| TE 文本编码（两段各一次：5.34 + 4.50） | 9.8 s |
| VAE 解码 `344`（480 帧） | 23.0–23.2 s |
| 出片 `191` | 3.2–3.3 s |
| 缝合 `306` | 0.27–0.30 s |
| 参考图 VAE 编码 `(1,544,544,3)` | 0.49 s |
| **合计（`Prompt executed`）** | **80.24 s** |

斜率来自 `steps=1` 对照（`312` = 28.87 s，`steps=3` = 53.26 s）：**12.2 s/步，截距 16.67 s**
（≈ TE 9.8 + 参考图编码 0.49 + 装载/准备）。

### 2.2 结论

两段 prompt 合并成一次前向，上限就是省掉第二次 TE ≈ **3.0 s（4%）**，
还要动 minimax 带参考图的 tokenize/encode 路径（要处理不同 ref 归属与填充），风险高于收益。
**建议跳过**，除非哪天 TE 占比再涨。

> 探针说明：给 `v2/h3_builder.py` 的 `clip.encode_from_tokens_scheduled(...)` 加 `H3_TE_DBG` 完全不打日志
> （ref2v 路径不经过它）；最后改为在 `comfy/sd.py` 的 `CLIP.encode_from_tokens_scheduled` 外层包计时
> （原实现重命名 `_encode_from_tokens_scheduled_impl`），同时给 `VAE.encode` 包计时，才拿到 5.34/4.50/0.49 这三个数。

---

## 3. 项③：`chunks >= 4` 卡死 —— 当前栈已不复现（更正）

当晚记录是“`chunks >= 4` 必卡死：双卡 100% 利用率、功耗仅 ~155 W（NCCL 自旋），rank1 无日志，
主进度条停在 2/4”。2026-12-10 深夜用五种组合逐一打，**全部跑通，没有一次出现 155 W 自旋签名**
（看到的都是 100% + 280~450 W，真在算）：

| 用例 | 片长 | 总耗时 | 采样 `312` | 解码 `344` | 秒/秒视频 |
|---|---|---|---|---|---|
| 4 段 × 5 s（fp16 VAE / cache Off） | 20 s | 105.1 s | 68.46 s | 25.45 s | 5.26 |
| **对照：2 段 × 10 s** | 20 s | **80.24 s** | 53.26 s | 23.0 s | **4.01** |
| 4 段 × 10 s | 40 s | 162.1 s | 107.77 s | 46.40 s | 4.05 |
| 6 段 × 5 s | 30 s | 141.1 s | 95.18 s | 37.90 s | 4.70 |
| 4 段 × 5 s（fp32 VAE + cache Auto，老配置） | 20 s | 156.3 s | 68.96 s | 75.53 s | 7.82 |
| 4 chunks 但时间轴只有 2 段（段数不匹配） | 20 s | 102.1 s | 67.82 s | 24.83 s | 5.11 |

排掉的三条嫌疑：

1. **段数本身** —— 4 段、6 段都过；
2. **老的 fp32 VAE + cache Auto 组合**（当夜记录时的启动配置）—— 也过；
3. **分块数与镜头段数不一致**（chunks=4 配 2 段 timeline，生产真实会遇到的形态）—— 也过。

剩下一律归到“当时的环境状态差异”（大概率是还没上 `--fp16-vae` 时的显存压力，或某个后来才补的补丁）。
**在没有更多线索前，不再把这条当已知 bug 追**。若以后再次复现，第一件事是抓
NCCL 层证据：`NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=COLL`，以及 buqi worker 自带的
`--collective-timeout 120` 是否最终抛错（真死锁应当有超时报告而不是无限挂）。

---

## 4. 项④（意外收获）：每个 chunk 都把 20 GB 权重重新 staged 一次

`/tmp/minimax_sp_worker1.log` 里每十几秒一条重复记录：

```
Model MiniMaxH3 prepared for dynamic VRAM loading. 19995MB Staged. 208 patches attached.
```

同样 20 秒片，段数从 2 变 4，**计算量其实是下降的**（序列短一半，注意力更省），
但总采样从 53.26 s 涨到 68.46 s，多花 15.2 s，折算每多一段 ≈ +7.6 s 纯 staging。

| 片长 / 分段 | 总耗时 | 秒/秒视频 |
|---|---|---|
| 20 s（**2 × 10 s**） | **80.24 s** | **4.01（最优）** |
| 20 s（4 × 5 s） | 105.1 s | 5.26 |
| 40 s（4 × 10 s） | 162.1 s | 4.05 |
| 30 s（6 × 5 s） | 141.1 s | 4.70 |

**生产口径直接定死：按 10 秒一段切，不要切 5 秒。** 40 s 片用 4×10 s 仍是 4.05 s/秒，近乎线性。

---

## 5. 调试开关清单（全部默认关，随时可复测）

| env | 作用 | 现状 |
|---|---|---|
| `H3_VAE_DBG` | `VAE.decode` 分批 + CLIP/VAE encode 计时日志 | 关（可开） |
| `H3_VAE_DECODE_MEM_GB` | 解码前显存预留 | 关（实测无效） |
| `H3_DECODE_UNLOAD` | 解码前 unload_all_models | 关（只回收 cuda:0） |
| `H3_DECODE_GPU2` / `H3_DECODE_GPU2_VAE` | 双 VAE 双卡并行 | **关，开启必崩进程** |
| `H3_DECODE_STACK` | batch 合并解码 | 关（无收益 + assembly 报错） |
| `H3_TE_DBG` | `v2/h3_builder.py` 内 TE 计时 | 关（ref2v 路径不触发） |

改动都包在 env 门控后面，备份文件留在原位：
`comfy/sd.py.bak_vaedbg / .bak_vaemem / .bak_encdbg`、
`decode_cache/nodes.py.bak_gpu2 / .bak_unload / .bak_stack`、`v2/h3_builder.py.bak_te`。

---

## 6. 冷/热态必须同态比较

同配置冷跑 89.63–97.67 s，热跑 80.24 s（`312` 冷 57.6–64.4 s vs 热 53.26 s）。
此前对外报的 81.1 s 属**热态**，任何对比都要说明态。

---

## 7. 复现命令

```bash
# 4 段 × 5 s（20 s 片）
python bench/bench_ref2v.py tag=c4 steps=3 sched=beta sampler=euler chunks=4 chunk_sec=5.0 cache=Off \
    lora=minimax_h3_ref2v_turbo_4step_v0.1_comfyui_resized_avg_rank_21_bf16.safetensors

# 段数不匹配（4 chunks / 2 段 timeline）
python bench/bench_ref2v_segs.py tag=mis42 steps=3 chunks=4 segs=2 chunk_sec=5.0 cache=Off \
    lora=minimax_h3_ref2v_turbo_4step_v0.1_comfyui_resized_avg_rank_21_bf16.safetensors

# 现场取证
grep -c "prepared for dynamic VRAM loading" /tmp/minimax_sp_worker1.log
grep "\[TIMING\]" /tmp/comfyui213.log | tail -8
```
