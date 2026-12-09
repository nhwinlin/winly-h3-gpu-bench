#!/usr/bin/env python3
"""把 Winly Drama 生产工作流（run_ep.py 的 A 路 / B 路）切到 buqi 双卡 SP 后端。

原理：
  生产工作流里所有下游节点（400 MiniMaxH3Director、312 H3ContinuumSamplerV39、
  344 H3DecodeCacheHelper、306 AssembleSeam）拿的 MODEL 都来自节点 "402"（HyperFlowLoader）。
  所以只要把 "402" 的 class_type 换成 MiniMaxH3SPUNETLoader（同为 MODEL 输出），
  再把 "403"（HyperFlowSigmas）换成 BasicScheduler，链路一条线全通，不用改任何下游节点。

接入方式（在 run_ep.py 里，build_api / build_api_b 返回 prompt 之后、post("/prompt") 之前）：

    from buqi_backend import apply_buqi
    apply_buqi(prompt, cfg)

cfg 里读这几个键（都可选）：
    backend            "hyperflow"(默认，不动) | "buqi"
    buqi_unet          默认 minimax_h3_fl2va_hyperflow_flash_fp8_scaled.safetensors
    buqi_weight_dtype  默认 "default"
    buqi_world_size    默认 2
    buqi_sigma         "simple"(默认) | "hyperflow"
    buqi_steps         默认 4
"""
import sys

DEFAULT_UNET = "minimax_h3_fl2va_hyperflow_flash_fp8_scaled.safetensors"


def apply_buqi(prompt, cfg=None):
    cfg = cfg or {}
    if (cfg.get("backend") or "hyperflow") != "buqi":
        return prompt, "unchanged"

    for nid in ("402", "403"):
        if nid not in prompt:
            raise SystemExit("prompt 里没有节点 %s，不是预期的 Winly Drama 工作流" % nid)

    unet = cfg.get("buqi_unet") or DEFAULT_UNET
    wdt = cfg.get("buqi_weight_dtype") or "default"
    world = int(cfg.get("buqi_world_size") or 2)

    prompt["402"] = {
        "class_type": "MiniMaxH3SPUNETLoader",
        "inputs": {"unet_name": unet, "weight_dtype": wdt,
                   "world_size": world, "devices": "auto"},
        "_meta": {"title": "buqi SP UNET (双卡)"},
    }

    steps = int(cfg.get("buqi_steps") or 4)
    if (cfg.get("buqi_sigma") or "simple") == "hyperflow":
        prompt["403"] = {
            "class_type": "HyperFlowSigmas",
            "inputs": {"model": ["402", 0], "steps": steps},
            "_meta": {"title": "HyperFlowSigmas"},
        }
    else:
        prompt["403"] = {
            "class_type": "BasicScheduler",
            "inputs": {"model": ["402", 0], "scheduler": "simple",
                       "steps": steps, "denoise": 1.0},
            "_meta": {"title": "BasicScheduler simple"},
        }

    # 文本编码器走 cuda:1，把 15.69GB 的 qwen3vl 从 GPU0 挪开，给 SP 留显存
    if "142" in prompt and prompt["142"].get("class_type") == "CLIPLoaderMultiGPU":
        prompt["142"]["inputs"]["device"] = cfg.get("clip_device") or "cuda:1"

    return prompt, "buqi:%s world=%d steps=%d sigma=%s" % (
        unet, world, steps, cfg.get("buqi_sigma") or "simple")


def check_divisibility(total_frames, world=2, patch=2, chunks=1):
    """SP 要求每个 chunk 的 token 数能被 world_size 整除。粗估告警，不阻塞。"""
    per_chunk = total_frames / max(chunks, 1)
    lat_t = int(per_chunk // patch)
    if lat_t % world != 0:
        print("[buqi] 注意：预计每 chunk latent 时间维 %d 不能被 world=%d 整除，"
              "SP 可能在 collective 处报 shape 不一致" % (lat_t, world), file=sys.stderr)
        return False
    return True


if __name__ == "__main__":
    p = {
        "402": {"class_type": "HyperFlowLoader",
                "inputs": {"unet_name": "x", "weights_in": ""}},
        "403": {"class_type": "HyperFlowSigmas", "inputs": {"model": ["402", 0], "steps": 4}},
        "312": {"class_type": "H3ContinuumSamplerV39",
                "inputs": {"model": ["402", 0], "sigmas": ["403", 0]}},
    }
    out, msg = apply_buqi(p, {"backend": "buqi"})
    print(msg, out["402"]["class_type"], out["403"]["class_type"],
          out["312"]["inputs"]["model"])
    check_divisibility(124, 2, 2, 1)
