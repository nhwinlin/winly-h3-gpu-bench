# HyperFlow INT8 × buqi SP 不兼容：根因与现有出路

调查日期 2026-12-09。目标问题：`hyperflow_flash_int8_convrot` 配 `MiniMaxH3SPUNETLoader`（buqi Ulysses SP）在 `cast_bias_weight` 报 AttributeError，`qkv_proj.weight` 为 None。

> 2026-12-10 补记：本条结论只针对 **HyperFlow 整模型**。`minimax_h3_ref2va_pruned_int8_convrot`（普通预量化 INT8 ConvRot 基座）配 buqi SP + ref2v Turbo LoRA 完全可用，已是当前生产方案。

## 结论先行

**不是“int8 与 SP 天生不兼容”**。buqi 官方就支持普通的预量化 INT8 ConvRot 权重；真正的问题是 **HyperFlow 的 INT8 是 “W8A8 INT8 + low-rank” 重打包结构**，`qkv_proj` 不再是一整块 Linear，而 SP 恰好靠“按行切 `qkv_proj` 权重做头分片”干活。

## 证据链

### 1. buqi 官方支持 int8_convrot

`buqi-code/buqi-minimax-h3-multigpu` 的示例工作流直接写：

```json
{"unet_name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
 "weight_dtype": "default", "world_size": 2, "devices": "auto"}
```

README 原话：“预量化 INT8/ConvRot checkpoint 必须使用 `weight_dtype=default`，由 ComfyUI 读取并保留量化 metadata，不要再次强制转换 dtype。”配套视频 VAE 为 `minimax_h3_video_vae_int8_convrot.safetensors`，音频 VAE 仍用 `minimax_h3_audio_vae_fp32`，解码走标准 `VAEDecode`。

### 2. SP 的分头机制靠切 qkv 权重行

2x-Spark fork（`Ajie16/ComfyUI-2x-Spark`）文档写明：`world_size ≤ 4` 时“广播调制后的隐状态，只用本卡那部分 `qkv_proj` 权重行做投影；fp8 权重按行切分是精确的，因为 scale 是 per-tensor”。所以 qkv 权重缺失 → 行切分拿到 None → `cast_bias_weight` 崩。

### 3. HyperFlow 的家就是 W8A8 + low-rank

`Video-Rebirth/hyperflow-h3-flash` 的模型对比表：INT8 是 **W8A8 INT8 + low-rank（约 16 GB）**，对比 GGUF 是 Q3_K_M–Q8_0（7.2–15.2 GB）。低秩分解 = 把原权重拆成两个小矩阵 + int8 scale，原来的 `qkv_proj` 整块 Linear 不存在了。

### 4. 社区没有现成补丁

- buqi 仓库 open issue 只有 2 条，无相关主题；README 的“不支持”清单包括 sparse attention、Fun ControlNet、动态 hooks/patches、与其他 MultiGPU wrapper 叠加 —— 我们这种组合不在它验证范围内。
- HyperFlow 官方支持 `--gpus 2/4/7/8` 的 context parallel，但只在自己的 Python 包（diffusers）里有，ComfyUI 节点不提供；多卡要 Linux/WSL2。

## 另一个必须记住的事实

SP **每张卡都存完整 DiT（不切权重）**，显存不会因双卡而降；省的是计算时间。2x-Spark 实测 832×480 双卡：89.7 s → 46.7 s，**1.95×**。

## 三条现实路径

| 路径 | 组合 | 预期 |
|---|---|---|
| A（推荐先试） | `minimax_h3_fl2va_pruned_int8_convrot` + Turbo 8 步 LoRA + buqi `world_size=2` | 双卡去噪 ~1.95×；按旧数据 41.4s/块折算可能落到 21–25s/块，可能比 HyperFlow 单卡 28.8 更快 |
| B（现有） | `hyperflow_flash_fp8_scaled` + `BasicScheduler(simple,4)` + buqi | 124 帧 50.0 s / 175 帧 60.0 s；画质偏软 |
| C（推上游） | 给 buqi 提 issue：`qkv_proj` 缺失时降级（每卡复制完整 qkv 后按 head 维度切片，或改 all-gather） | 未知工时，但能真正吃到“蒸馏 4 步 + 双卡” |

## 现场参数（开机后直接能用）

- ComfyUI 启动建议 `--enable-triton-backend`（HyperFlow 官方对 INT8 safetensors 的要求；或 PyTorch cu130+，本机已是 torch 2.13.0+cu130）
- buqi 的 `world_size` 必须整除 56 个头：1 / 2 / 4 / 7 / 8
- 环境变量：`MINIMAX_SP_DEVICES=0,1`，`MINIMAX_SP_COLLECTIVE_TIMEOUT=120`
- 本机盘上没有 `minimax_h3_video_vae_int8_convrot`，用 fp16 VAE + 标准 `VAEDecode` 也可

## 来源

- https://github.com/buqi-code/buqi-minimax-h3-multigpu
- https://github.com/Video-Rebirth/hyperflow-h3-flash
- https://github.com/Ajie16/ComfyUI-2x-Spark
- https://docs.comfy.org/zh/tutorials/video/minimax/minimax-h3
