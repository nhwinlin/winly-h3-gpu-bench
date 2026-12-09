#!/bin/bash
# buqi 双卡 Ulysses SP + fp16 VAE 的 ComfyUI 启动器
# 实测：--fp16-vae 让视频 VAE 解码从 ~26s/240帧 降到 ~12.5s/240帧，
#       与 fp32 解码逐帧比对像素一致（同种子同 latent）。
# 注意：SP 组按 (world_size, unet_name, weight_dtype, devices) 锁定，换 unet 必须重启。
set -e
COMFY_DIR="${COMFY_DIR:-/media/winly/新加卷/ComfyUI}"
PYTHON="${PYTHON:-/home/winly/venv213/bin/python}"
cd "$COMFY_DIR"

# 先优雅停旧实例；SP 卡死时不要 kill -9，会把消费卡 CUDA 上下文打成 locked
for p in $(ps -eo pid,args | grep -E "main.py --listen" | grep -v grep | awk '{print $1}'); do kill "$p"; done
sleep 3

export NCCL_P2P_LEVEL=NVL
export NCCL_MIN_NCHANNELS=8
export NCCL_MAX_NCHANNELS=16
export MINIMAX_SP_DEVICES=0,1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

nohup setsid "$PYTHON" main.py --listen 0.0.0.0 --port 8188 --fp16-vae \
  > /tmp/comfyui213.log 2>&1 < /dev/null &
echo "started (sp world=2, fp16 vae), log: /tmp/comfyui213.log"
