#!/usr/bin/env python3
"""raylight / xDiT 基准执行器（走官方 Minimax_H3_I2V_Raylight 那套节点栈）。

用法:
  python bench_ray.py mode=raylight frames=124 tag=raylight_124   # Ulysses=2, ring=1
  python bench_ray.py mode=xdit     frames=124 tag=xdit_124       # ring=2, ulysses=1

要点:
  1. 必须用 XFuserSamplerCustomAdvanced + RayBasicGuider + RayBasicScheduler，
     否则 XFuserKSamplerAdvanced 吐出的 latent 是 nested tensor，
     RayVAEDecodeDistributed 会报 "Distributed temporal decode requires a 5D video latent"。
  2. 末尾接普通 VAEDecode（与官方示例一致）。
  3. RayBasicScheduler 只接受内置 scheduler 枚举，塞不进 HyperFlowSigmas。
"""
import json, sys, time, uuid, urllib.request, urllib.error

ARG = dict(x.split("=", 1) for x in sys.argv[1:])
MODE = ARG.get("mode", "raylight")
FRAMES = int(ARG.get("frames", 124))
STEPS = int(ARG.get("steps", 4))
TAG = ARG.get("tag", "%s_%d" % (MODE, FRAMES))
UNET = ARG.get("unet", "minimax_h3_fl2va_hyperflow_flash_fp8_scaled.safetensors")
HOST = "http://127.0.0.1:8188"
PROMPT = ("A slow cinematic shot over a calm alpine lake at sunrise, mist drifting "
          "across the water, snow peaks reflected in the surface, gentle camera push in.")

if MODE == "raylight":
    UL, RING = 2, 1
elif MODE == "xdit":
    UL, RING = 1, 2
else:
    raise SystemExit("unknown mode " + MODE)

wf = {
    "ray_init": {"class_type": "RayInitializer", "inputs": {
        "ray_cluster_address": "local", "ray_cluster_namespace": "default",
        "GPU": 2, "ulysses_degree": UL, "ring_degree": RING, "cfg_degree": 1, "dp_degree": 1,
        "sync_ulysses": False, "clear_vram_after_sampling": False,
        "FSDP": False, "FSDP_CPU_OFFLOAD": False,
        "XFuser_attention": "TORCH_FLASH", "skip_comm_test": False, "use_mmap": False}},
    "ray_unet": {"class_type": "RayUNETLoader", "inputs": {
        "unet_name": UNET, "weight_dtype": "default", "ray_actors_init": ["ray_init", 0]}},
    "clip": {"class_type": "CLIPLoader", "inputs": {
        "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}},
    "vae_video": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
    "vae_audio": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
    "conditioning": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
        "clip": ["clip", 0], "vae": ["vae_video", 0], "prompt": PROMPT,
        "width": 832, "height": 480, "length": FRAMES}},
    "guider": {"class_type": "RayBasicGuider", "inputs": {
        "ray_actors": ["ray_unet", 0], "conditioning": ["conditioning", 0]}},
    "sigmas": {"class_type": "RayBasicScheduler", "inputs": {
        "ray_actors": ["ray_unet", 0], "scheduler": "simple", "steps": STEPS, "denoise": 1.0}},
    "sampler": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
    "sample": {"class_type": "XFuserSamplerCustomAdvanced", "inputs": {
        "add_noise": True, "noise_seed": 42424242, "guider": ["guider", 0],
        "sampler": ["sampler", 0], "sigmas": ["sigmas", 0],
        "latent_image": ["conditioning", 1]}},
    "decode_video": {"class_type": "VAEDecode", "inputs": {
        "samples": ["sample", 0], "vae": ["vae_video", 0]}},
    "decode_audio": {"class_type": "VAEDecodeAudio", "inputs": {
        "samples": ["sample", 0], "vae": ["vae_audio", 0]}},
    "create_video": {"class_type": "CreateVideo", "inputs": {
        "images": ["decode_video", 0], "audio": ["decode_audio", 0], "fps": 24.0, "bit_depth": 8}},
    "save": {"class_type": "SaveVideo", "inputs": {
        "video": ["create_video", 0], "filename_prefix": "bench/" + TAG, "format": "auto", "codec": "auto"}},
}

payload = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode()
req = urllib.request.Request(HOST + "/prompt", data=payload, headers={"Content-Type": "application/json"})
try:
    r = json.load(urllib.request.urlopen(req, timeout=60))
except urllib.error.HTTPError as e:
    print("HTTP", e.code, e.read().decode()[:3000]); raise SystemExit(1)
pid = r["prompt_id"]
print("[%s] submitted prompt_id=%s" % (TAG, pid), flush=True)

t0 = time.time()
last = -100
while True:
    time.sleep(5)
    try:
        h = json.load(urllib.request.urlopen(HOST + "/history/" + pid, timeout=30))
    except Exception as e:
        print("poll err", e, flush=True); continue
    if pid in h:
        print("[%s] outputs=%s" % (TAG, json.dumps(h[pid]["outputs"])[:900]), flush=True)
        print("[%s] done %.1fs" % (TAG, time.time() - t0), flush=True)
        break
    el = int(time.time() - t0)
    if el - last >= 20:
        last = el
        try:
            q = json.load(urllib.request.urlopen(HOST + "/queue", timeout=20))
            print("[%s] t=%ds running=%d" % (TAG, el, len(q.get("queue_running", []))), flush=True)
        except Exception:
            pass
    if el > 3600:
        print("[%s] TIMEOUT" % TAG, flush=True); break
