# 生产工作流接 buqi 双卡：接哪里、能不能接

## 1. 那个“工作流”到底在哪

仓库 `winly-drama-skill` 里没有 `.json` 工作流文件，工作流是代码搭出来的：
`scripts/run_ep.py` 读完导演台台本后直接拼 ComfyUI prompt。

- **A 路**（`build_api`）：`402 HyperFlowLoader` → `403 HyperFlowSigmas`
  → `400 MiniMaxH3Director` / `348 H3ContinuumReferenceImagesV39`
  → `312 H3ContinuumSamplerV39` → `344 H3DecodeCacheHelper` → `306 H3ContinuumAssembleSeamV35`
  → `228 CreateVideo` → `191 SaveVideo`
- **B 路**（`build_api_b`）：同样的头，需要采样器换成 `H3SeamlessChainSampler`

## 2. 接点只有一个：节点 `402`

下游所有吃 MODEL 的节点（400 / 312 / 344 / 306）拿的都是 `["402", 0]`，
所以只要把 `402` 的 class_type 从 `HyperFlowLoader` 换成 `MiniMaxH3SPUNETLoader`，
节点 id 不变，连线一条不断，下游一行不用改。`403` 的 sigma 必须跟着换。

## 3. 运行条件矩阵（关键）

| 模型 | sigma | buqi 双卡 | 结论 |
|---|---|---|---|
| `hyperflow_flash_fp8_scaled` 20.96GB | `BasicScheduler(simple,4)` | ✅ | 已实测 124帧 50.0s / 175帧 60.0s，画面偏软（未蒸馏模型硬砍 4 步） |
| `hyperflow_flash_fp8_scaled` | `HyperFlowSigmas(4)` | ❌ | 彩色噪点（sigma 表只给蒸馏权重用） |
| `hyperflow_flash_int8_convrot` 15.89GB | `HyperFlowSigmas(4)` | ❌ | `qkv_proj.weight` 为 None → `cast_bias_weight` AttributeError |
| `hyperflow_flash_int8_convrot` | `HyperFlowSigmas(4)` | — | 单卡能跑（生产基线，约 28s/块），但只吃一张卡 |
| hyperflow `Q4_K_M` gguf 9.05GB | `HyperFlowSigmas(4)` | 未测 | 唯一可能做到“真 4 步蒸馏 + 双卡”的组合，需先试 |

一句话：**“buqi + HyperFlow 真蒸馏”目前没有成功路径**，两个硬约束——
int8_convrot 权重与 SP 不兼容；HyperFlowSigmas 对 fp8 非蒸馏权重无效。

## 4. 怎么接（3 行）

`scripts/buqi_backend.py` 已经放在 `bench/` 里，用法：

```python
# run_ep.py，build_api / build_api_b 返回 prompt 之后、post("/prompt") 之前
from buqi_backend import apply_buqi
apply_buqi(prompt, cfg)
```

cfg 里 `backend: "buqi"` 就切到双卡；`build_api_b` 同理（B 路的 H3SeamlessChainSampler
同样只吃 `["402", 0]`）。其余字段：

```json
{
  "backend": "buqi",
  "buqi_unet": "minimax_h3_fl2va_hyperflow_flash_fp8_scaled.safetensors",
  "buqi_weight_dtype": "default",
  "buqi_world_size": 2,
  "buqi_sigma": "simple",
  "buqi_steps": 4,
  "clip_device": "cuda:1"
}
```

模块还会顺手把 `142 CLIPLoaderMultiGPU` 的 device 改到 `cuda:1`，
把 15.69GB 的 qwen3vl 从 GPU0 挪开，否则 SP 切完头很容易 OOM。

## 5. 两个必须先验证的雷

1. **chunk 整除**：SP 按 world_size=2 切 token，每个 chunk 的 latent 时间维（frames//2）
   必须能被 2 整除。`check_divisibility()` 会先告警；135/175 这类奇数帧要加到 176。
2. **导演台分段**：`312` 是逐 chunk 循环采样的，每 chunk 帧数由 `chunk_seconds` 决定。
   单 chunk 太短（<49 帧）时 SP 通信量占比会高到把双卡优势吃完，建议 `chunk_seconds ≥ 5s`。

## 6. 下一步（需算力机在线）

1. `backend=buqi` 跑一条 8 秒、两段的小片，确认 `312` → `344` → `306` 链路能出带声画面；
2. 同一段再跑 `hyperflow_flash_int8_convrot + HyperFlowSigmas` 单卡对照，看画质差；
3. 想真吃到双卡 + 真蒸馏，先试 hyperflow `Q4_K_M` gguf 能不能过 `MiniMaxH3SPUNETLoader`（大概率不行，
   因为 gguf 要 ComfyUI-GGUF 的 loader 解量化）——不行就回到方案 A。
