#!/usr/bin/env python3
"""ComfyUI 双卡并行基准执行器（prompt API 提交 + 轮询计时）。

用法:
  python bench_all.py mode=buqi      frames=124 sigma=simple    tag=buqi_124_simple
  python bench_all.py mode=buqi      frames=175 sigma=hyperflow tag=buqi_175_hf
  python bench_all.py mode=distorch  frames=124 sigma=simple    tag=multigpu_124_simple alloc="cuda:0,9gb;cuda:1,11gb;cpu,*"

mode:
  buqi     MiniMaxH3SPUNETLoader（Ulysses SP，真跨卡）
  mg       UNETLoaderMultiGPU（单卡指定设备）
  distorch UNETLoaderDisTorch2MultiGPU（拆模块，实测对 H3 无效）

sigma:
  simple     BasicScheduler(simple, steps)
  hyperflow  HyperFlowSigmas（仅对 hyperflow 蒸馏 int8 权重有效）
"""
import json, sys, time, uuid, urllib.request, urllib.error

ARG = dict(x.split("=", 1) for x in sys.argv[1:])
MODE = ARG.get("mode", "buqi")
FRAMES = int(ARG.get("frames", 124))
STEPS = int(ARG.get("steps", 4))
SIGMA = ARG.get("sigma", "simple")
TAG = ARG.get("tag", "%s_%d_%s" % (MODE, FRAMES, SIGMA))
UNET = ARG.get("unet", "minimax_h3_fl2va_hyperflow_flash_fp8_scaled.safetensors")
HOST = "http://127.0.0.1:8188"
PROMPT = ("A slow cinematic shot over a calm alpine lake at sunrise, mist drifting "
          "across the water, snow peaks reflected in the surface, gentle camera push in.")

if MODE == "buqi":
    loader = {"class_type": "MiniMaxH3SPUNETLoader", "inputs": {
        "unet_name": UNET, "weight_dtype": "default", "world_size": 2, "devices": "auto"}}
elif MODE == "mg":
    loader = {"class_type": "UNETLoaderMultiGPU", "inputs": {
        "unet_name": UNET, "weight_dtype": "default", "device": "cuda:0"}}
elif MODE == "distorch":
    loader = {"class_type": "UNETLoaderDisTorch2MultiGPU", "inputs": {
        "unet_name": UNET, "weight_dtype": "default", "compute_device": "cuda:0",
        "virtual_vram_gb": 8.0, "donor_device": "cuda:1",
        "expert_mode_allocations": ARG.get("alloc", ""), "eject_models": True}}
else:
    raise SystemExit("bad mode")

wf = {
    "unet": loader,
    "clip": {"class_type": "CLIPLoader", "inputs": {
        "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}},
    "vae_video": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
    "vae_audio": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
    "conditioning": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
        "clip": ["clip", 0], "vae": ["vae_video", 0], "prompt": PROMPT,
        "width": 832, "height": 480, "length": FRAMES}},
    "guider": {"class_type": "BasicGuider", "inputs": {
        "model": ["unet", 0], "conditioning": ["conditioning", 0]}},
    "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": 42424242}},
    "sampler": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
    "sample": {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["sampler", 0],
        "sigmas": ["sigmas", 0], "latent_image": ["conditioning", 1]}},
    "decode_video": {"class_type": "VAEDecode", "inputs": {
        "samples": ["sample", 0], "vae": ["vae_video", 0]}},
    "decode_audio": {"class_type": "VAEDecodeAudio", "inputs": {
        "samples": ["sample", 0], "vae": ["vae_audio", 0]}},
    "create_video": {"class_type": "CreateVideo", "inputs": {
        "images": ["decode_video", 0], "audio": ["decode_audio", 0], "fps": 24.0, "bit_depth": 8}},
    "save": {"class_type": "SaveVideo", "inputs": {
        "video": ["create_video", 0], "filename_prefix": "bench/" + TAG, "format": "auto", "codec": "auto"}},
}
if SIGMA == "hyperflow":
    wf["sigmas"] = {"class_type": "HyperFlowSigmas", "inputs": {"model": ["unet", 0], "steps": STEPS}}
else:
    wf["sigmas"] = {"class_type": "BasicScheduler", "inputs": {
        "model": ["unet", 0], "scheduler": "simple", "steps": STEPS, "denoise": 1.0}}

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
