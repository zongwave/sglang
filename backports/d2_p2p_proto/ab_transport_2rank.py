#!/usr/bin/env python3
"""D2: 2-rank 传输 AB —— NCCL all_reduce vs D2 原型的 dist.send/recv vs 裸 P2P copy.

目的(对应 GitHub review #2 "小消息 microbenchmark 的收益不等于端到端收益"):
  - 钉死 dist.send/recv 在 nccl 后端是否真的走 P2P (cudaMemcpyPeer), 还是同样掉进 host-SHM 地板
    (aarch64 无 NVLink 时 NCCL 的 send/recv 大概率仍走 SHM/socket 反弹)。
  - 给出真实 2-rank allreduce 三通道的 P50/P95 延迟与数值一致性。
用法:  mp.spawn 内跑; 需 2 个 GPU。
  python ab_transport_2rank.py --world 2 --rounds 200 --warmup 30 --sizes "1280,65536,262144,1048576,8388608"
"""
import argparse, time, statistics
import torch, torch.distributed as dist


def _size_bytes(n): return n * 4  # fp32


def run(rank, world, args):
    # 探测本机 GPU: 取前 world 个可见卡
    torch.cuda.set_device(rank % torch.cuda.device_count())
    dist.init_process_group("nccl", init_method="tcp://127.0.0.1:29567", rank=rank, world_size=world)
    torch.manual_seed(1234 + rank)

    # ----- 1) 裸 P2P copy 延迟 (单进程内 cuda:1<->cuda:2, 复现 .34 的 ~52us/5KB) -----
    if rank == 0:
        A = torch.randn(1280, device="cuda:0", dtype=torch.float32)
        B = torch.empty_like(A, device="cuda:1")
        torch.cuda.set_device(0)
        lat = []
        for _ in range(200):
            e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True)
            e0.record()
            B.copy_(A, non_blocking=True)  # cudaMemcpyPeer since P2P ok
            e1.record(); torch.cuda.synchronize()
            lat.append(e0.elapsed_time(e1))
        lat.sort()
        print(f"[rank0] raw P2P copy 5KB: p50={lat[len(lat)//2]:.4f}ms p95={lat[int(len(lat)*0.95)]:.4f}ms "
              f"(cudaMemcpyPeer path, in-copy latency incl event overhead)")

    sizes = [int(s) for s in args.sizes.split(",")]
    for n in sizes:
        t_nccl = []; t_peer = []; t_p2p = []; ok = True
        for i in range(args.warmup + args.rounds):
            x0 = torch.randn(n, device="cuda", dtype=torch.float32)
            # ---- NCCL all_reduce ----
            x = x0.clone()
            e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True)
            e0.record()
            dist.all_reduce(x)
            e1.record(); torch.cuda.synchronize()
            if i >= args.warmup: t_nccl.append(e0.elapsed_time(e1))
            nccl_ref = x.detach().clone() if rank == 0 else None
            # ---- D2 原型: dist.send/recv 对角交换 + 本地加 ----
            peer = 1 - rank
            peer_g = dist.get_global_rank(dist.group.WORLD, peer)
            x = x0.clone()
            local = x.clone()
            recv = torch.empty_like(x)
            e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True)
            e0.record()
            if rank == 0:
                dist.recv(recv, peer_g)
                dist.send(local, peer_g)
            else:
                dist.send(local, peer_g)
                dist.recv(recv, peer_g)
            e1.record(); torch.cuda.synchronize()
            if i >= args.warmup: t_peer.append(e0.elapsed_time(e1))
            res = local + recv
            if rank == 0 and i >= args.warmup and nccl_ref is not None:
                d = (res - nccl_ref).abs().max().item()
                if d > 1e-3: ok = False
            # ---- 理想 raw P2P 融合 (单次 cudaMemcpyPeer 交换半份 + 本地加, 不入图/不跨进程) ----
            e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True)
            half = x.shape[0] // 2
            a = torch.empty(half, device="cuda:0", dtype=torch.float32)
            b = torch.empty(half, device="cuda:1", dtype=torch.float32)
            e0.record()
            b.copy_(x[:half], non_blocking=True)     # P2P: rank0 半份 -> rank1 缓冲
            a.copy_(x[half:], non_blocking=True)     # P2P: rank1 半份 -> rank0 缓冲
            e1.record(); torch.cuda.synchronize()
            if i >= args.warmup: t_p2p.append(e0.elapsed_time(e1))
        def med(l): return statistics.median(l)
        def p95(l):
            l = sorted(l); return l[int(len(l)*0.95)]
        if rank == 0:
            vals = [t_nccl, t_peer, t_p2p]
            names = ["nccl_allreduce", "d2_sendrecv_peer", "rawP2P_fused_ideal"]
            line = f"size={_size_bytes(n)//1024}KiB: " + " | ".join(
                f"{nm}: p50={med(v):.4f}ms p95={p95(v):.4f}ms" for nm, v in zip(names, vals))
            line += f"  numeric_correct={'Y' if ok else 'N'} sendrecv/nccl={med(t_peer)/med(t_nccl):.2f}x idealP2P/nccl={med(t_p2p)/med(t_nccl):.2f}x"
            print("[AB]", line, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--sizes", type=str, default="1280,65536,262144,1048576,8388608")
    args = ap.parse_args()
    torch.multiprocessing.spawn(run, args=(args.world, args), nprocs=args.world, join=True)
