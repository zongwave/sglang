#!/usr/bin/env python3
"""D2 P2P 原型数值对拍: peer_allreduce_2rank vs tensor_model_parallel_all_reduce.

在 .34 上跑法（维护窗）:
  python verify_peer_vs_nccl.py --size 8192 --rounds 5
要求: torch.distributed 2-rank init（mp.spawn 或 srun）, GPU2/3。
验证标准: per-element maxdiff < 1e-5 (bf16), 并报 cos/RMSE。
"""
import argparse
import torch
import torch.distributed as dist


def run(rank, world, args):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.manual_seed(42)
    ref = None
    for r in range(args.rounds):
        x = torch.randn(args.size, device="cuda", dtype=torch.float32)
        # NCCL 参考
        ng = dist.new_group([0, 1])
        if rank == 0:
            ref = x.clone()
        # P2P 原型
        from sglang.srt.layers.wz_peer.peer_allreduce import peer_allreduce_2rank
        peer = peer_allreduce_2rank(x, ng)
        # NCCL allreduce 对照
        dist.all_reduce(x)
        if rank == 0:
            d = (peer - x).abs()
            maxd = d.max().item()
            rmse = d.pow(2).mean().sqrt().item()
            print(f"round {r}: {'OK' if maxd < args.tol else 'FAIL'} maxdiff={maxd:.2e} rmse={rmse:.2e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=8192)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--world", type=int, default=2)
    args = ap.parse_args()
    # 简易: rank 通过环境 TORCH_RANK / 或 python -m torch.distributed.run
    import os
    rank = int(os.environ.get("RANK", "0"))
    run(rank, args.world, args)
