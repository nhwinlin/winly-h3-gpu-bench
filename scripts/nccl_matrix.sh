#!/bin/bash
# NVLink 调参矩阵：4 种消息尺寸 × 4 组 NCCL 参数
# 先确保没有别的带宽压测在跑: pgrep -f mem_stress && kill ...
cd /home/winly
TR=/home/winly/venv/bin/torchrun
PORT=29601

for MB in 512 128 64 32; do
  echo ""
  echo "=========== 消息 ${MB}MB ==========="
  echo -n "  基线            : "
  env $TR --nproc_per_node=2 --master_port=$PORT nccl_bench.py $MB 2>/dev/null | grep -E "GB/s"
  PORT=$((PORT+1))
  echo -n "  +通道8/16       : "
  env NCCL_MIN_NCHANNELS=8 NCCL_MAX_NCHANNELS=16 $TR --nproc_per_node=2 --master_port=$PORT nccl_bench.py $MB 2>/dev/null | grep -E "GB/s"
  PORT=$((PORT+1))
  echo -n "  +通道+LL128     : "
  env NCCL_MIN_NCHANNELS=8 NCCL_MAX_NCHANNELS=16 NCCL_PROTO=LL128 $TR --nproc_per_node=2 --master_port=$PORT nccl_bench.py $MB 2>/dev/null | grep -E "GB/s"
  PORT=$((PORT+1))
  echo -n "  +通道+Simple    : "
  env NCCL_MIN_NCHANNELS=8 NCCL_MAX_NCHANNELS=16 NCCL_PROTO=Simple $TR --nproc_per_node=2 --master_port=$PORT nccl_bench.py $MB 2>/dev/null | grep -E "GB/s"
  PORT=$((PORT+1))
done
