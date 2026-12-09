#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ComfyUI 节点级耗时探针（drop-in custom node）

用法：拷到 ComfyUI/custom_nodes/node_timing_hook.py，重启 ComfyUI。
行为：monkeypatch execution.get_output_data，打印每个执行节点耗时到主日志：

  [TIMING] 312 H3ContinuumSamplerV39 36.74s
  [TIMING] 344 H3DecodeCacheHelper 12.70s

只计时、不改任何计算，可随时删掉。
ComfyUI 自带只报整次 prompt 的 "Prompt executed in N seconds"，看不到单节点。
"""
import time

try:
    import execution as _ex

    _orig = _ex.get_output_data

    async def _timed(prompt_id, unique_id, obj, input_data_all, *args, **kwargs):
        t0 = time.perf_counter()
        result = await _orig(prompt_id, unique_id, obj, input_data_all, *args, **kwargs)
        dt = time.perf_counter() - t0
        print("[TIMING] %s %s %.2fs" % (unique_id, type(obj).__name__, dt), flush=True)
        return result

    _ex.get_output_data = _timed
    print("[TIMING] hook installed", flush=True)
except Exception as e:
    print("[TIMING] hook failed: %r" % (e,), flush=True)

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
