import ctypes
import sys

# 显存超频：直调 NVML 的 nvmlDeviceSetMemClkVfOffset（消费卡驱动不暴露 --lock-memory-clocks）
offset = int(sys.argv[1]) if len(sys.argv) > 1 else 0

ml = ctypes.CDLL("libnvidia-ml.so.1")
if ml.nvmlInit_v2() != 0:
    print("nvmlInit failed")
    sys.exit(1)

ok = 0
for i in (0, 1):
    h = ctypes.c_void_p()
    if ml.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(i), ctypes.byref(h)) != 0:
        print(f"GPU{i}: handle failed")
        continue
    r = ml.nvmlDeviceSetMemClkVfOffset(h, ctypes.c_int(offset))
    cur = ctypes.c_int(0)
    ml.nvmlDeviceGetMemClkVfOffset(h, ctypes.byref(cur))
    print(f"GPU{i}: set({offset}) ret={r}, now={cur.value}")
    if r == 0:
        ok += 1
print(f"applied on {ok}/2 GPUs")
