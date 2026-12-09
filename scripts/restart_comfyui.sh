#!/bin/bash
# 重启 ComfyUI（venv213 / torch 2.13.0+cu130）并顺便 export NCCL 调优三行
# 注意：进程命令行是相对路径 main.py，pkill -f "ComfyUI/main.py" 匹配不到
for p in $(ps -eo pid,args | grep -E "main.py --listen" | grep -v grep | awk '{print $1}'); do
  echo "kill $p"; kill $p
done
sleep 5
for p in $(ps -eo pid,args | grep -E "main.py --listen" | grep -v grep | awk '{print $1}'); do
  echo "kill -9 $p"; kill -9 $p
done
sleep 2
ss -lntp 2>/dev/null | grep 8188 && echo "端口仍占用" || echo "端口已释放"

cd "/media/winly/新加卷/ComfyUI" || exit 1
export NCCL_P2P_LEVEL=NVL
export NCCL_MIN_NCHANNELS=8
export NCCL_MAX_NCHANNELS=16
nohup setsid /home/winly/venv213/bin/python main.py --listen 0.0.0.0 --port 8188 \
  > /tmp/comfyui213.log 2>&1 < /dev/null &
echo "已启动"
