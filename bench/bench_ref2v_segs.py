# -*- coding: utf-8 -*-
"""ref2v 生产图形态 × buqi 双卡 SP × LoRA 蒸馏 基准（段数可变体）

与 bench_ref2v.py 完全一致，只多一个 `segs` 参数：时间轴镜头段数可以和 `chunks` 不同，
用来复现“分块数 ≠ 镜头段数”的形态（生产里 timeline 段数与 chunks 经常不一致）。

用法：
  python bench_ref2v_segs.py tag=mis42 steps=3 chunks=4 segs=2 chunk_sec=5.0 cache=Off \\
      lora=minimax_h3_ref2v_turbo_4step_v0.1_comfyui_resized_avg_rank_21_bf16.safetensors

参数：tag unet lora steps sched sampler chunks segs chunk_sec width height ref dtype world seed lora_strength clip cache
"""
import json, sys, time, urllib.request, urllib.error, uuid

HOST = "http://127.0.0.1:8188"
ARGS = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)

TAG = ARGS.get("tag", "ref2v")
UNET = ARGS.get("unet", "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
LORA = ARGS.get("lora", "minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_resized_avg_rank_20_bf16.safetensors")
STEPS = int(ARGS.get("steps", "8"))
SCHED = ARGS.get("sched", "beta")
SAMPLER = ARGS.get("sampler", "euler")
CHUNKS = int(ARGS.get("chunks", "2"))
CHUNK_SEC = float(ARGS.get("chunk_sec", "5.0"))
W = int(ARGS.get("width", "736"))
H = int(ARGS.get("height", "416"))
REF = ARGS.get("ref", "example.png")
DTYPE = ARGS.get("dtype", "default")
WORLD = int(ARGS.get("world", "2"))
SEED = int(ARGS.get("seed", "42424242"))
LO = ARGS.get("lora_strength", "1.0")
CACHE = ARGS.get("cache", "Off")  # Auto 会磁盘回写，实测多花 ~14s，生产用 Off

SEGS = int(ARGS.get("segs", str(CHUNKS)))  # 时间轴段数；可与 chunks 不同
frames = [int(round(CHUNK_SEC * 24))] * CHUNKS
total = sum(frames)
seg_frames = [total // SEGS] * SEGS
seg_frames[-1] = total - sum(seg_frames[:-1])
PROMPT_A = ("A lone traveler in a dark raincoat stands at the edge of a misty mountain lake at dawn, "
            "breathing slowly, coat hem moving in the wind. Cinematic wide shot, soft natural light, "
            "water reflection, ambient wind and distant birds.")
PROMPT_B = ("The same traveler turns and walks a few steps along the shoreline, boots sinking into wet gravel, "
            "mist drifting across the surface of the lake. Ambient water lapping, soft wind.")

tl = {"totalFrames": total, "frameRate": 24, "width": W, "height": H,
      "global": {"prompt": "A quiet dawn by an alpine lake, cinematic natural light."},
      "segments": []}
start = 0
for i in range(SEGS):
    prompt = PROMPT_A if i == 0 else PROMPT_B
    tl["segments"].append({
        "id": "%s%d" % (TAG, i + 1), "start": start, "length": seg_frames[i],
        "frameCount": seg_frames[i], "durationSec": seg_frames[i] / 24.0,
        "prompt": prompt, "taskType": "", "refs": [], "referenceVideo": {},
        "genImage": {"imageFile": ""}, "negativePrompt": "",
    })
    start += seg_frames[i]

s312 = {
    "prompt_mode": "Auto", "chunks": CHUNKS, "chunk_seconds": CHUNK_SEC,
    "aspect": "Landscape 16:9", "preset": "Draft — 0.30 MP", "custom_mp": 0.3,
    "continuity": "Balanced — 22 frames", "base_seed": SEED, "audio_continuity": True,
    "diagnostics": "Basic", "reroll_from_chunk": "Auto", "reroll_nonce": 0,
    "strict_compatibility": True, "debug": False, "show_preview": False,
    "run_storage": "Off", "run_name": TAG, "reference_size": "Match Output",
    "project_id": "", "video_reference_size": "Efficient - 0.4 MP",
    "continuation_backend": "Standard", "generation_mode": "Full Run",
    "review_action": "Continue / Next", "take_group": 0, "take_revision_id": "",
    "take_action": "Automatic", "size_source": "Manual", "width": W, "height": H,
    "video_reference_mode": "Repeat Reference",
}

p = {}
p["401"] = {"class_type": "H3DirectorBridge", "inputs": {
    "director_node_id": "400", "passthrough": "",
    "include_global_on_first_chunk": True, "fallback_to_single_chunk": True}}
p["139"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": SAMPLER}}
p["135"] = {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}}
p["136"] = {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}}
p["142"] = {"class_type": "CLIPLoaderMultiGPU", "inputs": {
    "clip_name": ARGS.get("clip", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"), "type": "minimax", "device": "cuda:0"}}
p["402"] = {"class_type": "MiniMaxH3SPUNETLoader", "inputs": {
    "unet_name": UNET, "weight_dtype": DTYPE, "world_size": WORLD, "devices": "auto"}}
p["405"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
    "model": ["402", 0], "lora_name": LORA, "strength_model": float(LO)}}
p["406"] = {"class_type": "BasicScheduler", "inputs": {
    "model": ["405", 0], "scheduler": SCHED, "steps": STEPS, "denoise": 1.0}}
p["316"] = {"class_type": "H3EasyLoadImage", "inputs": {"image": REF}}
p["348"] = {"class_type": "H3ContinuumReferenceImagesV39", "inputs": dict({
    "reference_use": "Per chunk",
    "reference_image_1": ["316", 0],
    "reference_r1_chunks": "1-%d" % CHUNKS,
}, **{("reference_r%d_chunks" % i): "off" for i in range(2, 10)})}
p["400"] = {"class_type": "MiniMaxH3Director", "inputs": {
    "model": ["405", 0], "video_vae": ["135", 0], "audio_vae": ["136", 0], "clip": ["142", 0],
    "task_type": "r2v — 参考主体生视频(Reference to Video)",
    "global_prompt": "A quiet dawn by an alpine lake, cinematic natural light.",
    "bd_grp_sample": "采样设置",
    "cfg": 1.0, "seed": SEED, "frame_rate": 24.0, "width": W, "height": H,
    "ref_max_size": W, "total_frames": total,
    "timeline_data": json.dumps(tl, ensure_ascii=False)}}
p["312"] = {"class_type": "H3ContinuumSamplerV39", "inputs": dict(s312, **{
    "model": ["405", 0], "clip": ["142", 0], "video_vae": ["135", 0],
    "sampler": ["139", 0], "sigmas": ["406", 0], "sequence_prompt": ["401", 0],
    "reference_images": ["348", 0]})}
p["344"] = {"class_type": "H3DecodeCacheHelper", "inputs": {
    "cache_mode": CACHE, "ram_budget_mb": 256, "disk_budget_gb": 8, "reset_token": 0,
    "video_samples": ["312", 0], "video_vae": ["135", 0],
    "audio_samples": ["312", 1], "audio_vae": ["136", 0]}}
p["306"] = {"class_type": "H3ContinuumAssembleSeamV35", "inputs": {
    "exact_total_duration": True, "audio_seam": "Auto", "video_seam": "Auto",
    "buffer_backend": "Auto", "diagnostics": "Basic",
    "images": ["344", 0], "audio": ["344", 1],
    "assembly_plan": ["312", 2], "driving_audio": ["312", 4]}}
p["228"] = {"class_type": "CreateVideo", "inputs": {
    "images": ["306", 0], "audio": ["306", 1], "fps": 24.0, "color_space": "sRGB"}}
p["191"] = {"class_type": "SaveVideo", "inputs": {
    "video": ["228", 0], "filename_prefix": "bench/%s" % TAG, "format": "auto"}}

req = urllib.request.Request(HOST + "/prompt",
                             data=json.dumps({"prompt": p, "client_id": "ref2v-" + uuid.uuid4().hex[:6]}).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.time()
try:
    r = json.load(urllib.request.urlopen(req, timeout=120))
except urllib.error.HTTPError as e:
    print("HTTP", e.code); print(e.read().decode("utf-8", "replace")[:3000]); sys.exit(1)
if r.get("node_errors"):
    print("node_errors:", json.dumps(r["node_errors"], ensure_ascii=False)[:3000]); sys.exit(1)
pid = r["prompt_id"]
print("[%s] submitted %s  chunks=%d segs=%d frames/chunk=%d total=%d steps=%d %s/%s cache=%s lora=%s"
      % (TAG, pid, CHUNKS, SEGS, frames[0], total, STEPS, SAMPLER, SCHED, CACHE, LORA[:40]))
while time.time() - t0 < 1800:
    el = time.time() - t0
    try:
        h = json.load(urllib.request.urlopen(HOST + "/history/" + pid, timeout=10))
        if pid in h:
            outs = []
            for nid, o in (h[pid].get("outputs") or {}).items():
                for v in (o.get("videos") or []) + (o.get("gifs") or []):
                    outs.append(v.get("subfolder", "") + "/" + (v.get("filename") or ""))
            print("[%s] done %.1fs outputs=%s" % (TAG, el, outs))
            sys.exit(0)
    except Exception:
        pass
    if int(el) % 15 < 3:
        print("[%s] t=%ds running" % (TAG, int(el)), flush=True)
    time.sleep(3)
print("[%s] TIMEOUT" % TAG)
