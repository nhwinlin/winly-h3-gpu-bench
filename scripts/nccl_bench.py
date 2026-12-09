import os, sys, torch, torch.distributed as dist, time

# NVLink 带宽基准：单次 all_reduce 的 bus bw
# 用法: torchrun --nproc_per_node=2 nccl_bench.py <消息MB>
dist.init_process_group('nccl')
rank = dist.get_rank()
local = int(os.environ.get('LOCAL_RANK', rank))
torch.cuda.set_device(local)

mb = int(sys.argv[1]) if len(sys.argv) > 1 else 512
size = mb * 1024 * 1024 // 4
t = torch.randn(size, dtype=torch.float32, device=torch.device('cuda', local))

for _ in range(5):
    dist.all_reduce(t)
dist.barrier(); torch.cuda.synchronize()

reps = max(20, int(2000 / max(mb, 1)))
t0 = time.time()
for _ in range(reps):
    dist.all_reduce(t)
dist.barrier(); torch.cuda.synchronize()
dt = time.time() - t0

if rank == 0:
    busbw = (t.numel() * 4) * reps / dt / 1e9
    print("%dMB all_reduce: %.2f GB/s  (reps=%d)" % (mb, busbw, reps))

dist.destroy_process_group()
