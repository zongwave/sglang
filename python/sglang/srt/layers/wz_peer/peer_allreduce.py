"""D2 P2P single-boundary prototype (env-gated, default OFF).

Replaces the NCCL all_reduce on a ColumnParallelLinear output with a 2-rank
peer (P2P) reduce for the .34 H100-PCIe host-SHM case:
  - Eager path only first (CUDA graph capture on aarch64 already shown to
    invalidate on P2P; see HANDOFF).
  - rank 0 sends its half -> rank 1; rank 1 adds and sends sum back; or simpler
    symmetric exchange of halves followed by local add.
Primary purpose: measure whether replacing NCCL-SHM (~0.35-0.5ms) with P2P
(~52us / 5KB D2D) reduces per-step latency on a single boundary, per GitHub
review #2 (minimal one-boundary prototype, numerical + graph + soak gates).

Gate: SGLANG_WZ_P2P_REDUCE=1 (default off). Never touched when off.
"""
import os
import torch

_ENABLED = os.environ.get("SGLANG_WZ_P2P_REDUCE", "0") == "1"
_NUM_VERIFIED = 0


def enabled() -> bool:
    return _ENABLED


def peer_allreduce_2rank(x: torch.Tensor, group) -> torch.Tensor:
    """2-rank allreduce via peer memory copy + local add.

    group is a torch.distributed ProcessGroup; expected world size 2.
    Only used on the eager (non-CUDA-graph) path in this first prototype.
    """
    # NOTE: capture-invalidated on aarch64 in graph; caller must ensure eager.
    torch.cuda.synchronize()
    rank = group.rank()
    world = group.size()
    assert world == 2, "wz peer reduce prototype assumes world_size=2"
    peer = 1 - rank
    local = x.clone()  # avoid in-place aliasing
    # Device-id based P2P check: can_device_access_peer(peer_dev_id, curr_dev_id)
    # .34 is TP2 with rank0->GPU#2 (device 2), rank1->GPU#3 (device 3).
    curr_dev = torch.cuda.current_device()
    peer_dev = curr_dev + (1 if rank == 0 else -1)  # adjacent GPUs by rank order
    if not torch.cuda.can_device_access_peer(peer_dev, curr_dev):
        # fallback to NCCL if P2P not usable at this boundary
        from sglang.srt.distributed import tensor_model_parallel_all_reduce as _n
        return _n(x)
    # Exchange full tensor to peer via torch.distributed send/recv (the API
    # that sglang's P2P transport uses on ProcessGroup, see parallel_state.py).
    # Two ranks must not BOTH send() first (sync send blocks until the peer
    # recv's -> deadlock).  Use diagonal roles to avoid it:
    #   rank0: recv(peer) then send(self);  rank1: send(self) then recv(peer)
    import torch.distributed as dist
    peer_global = dist.get_global_rank(group, peer)
    recv = torch.empty_like(x)
    if rank == 0:
        torch.distributed.recv(recv, peer_global, group)
        torch.distributed.send(local, peer_global, group)
    else:
        torch.distributed.send(local, peer_global, group)
        torch.distributed.recv(recv, peer_global, group)
    torch.cuda.synchronize()
    result = local + recv
    return result


def tensor_model_parallel_all_reduce(x: torch.Tensor) -> torch.Tensor:
    # local shim to resolve fallback import at runtime
    from sglang.srt.distributed import tensor_model_parallel_all_reduce as _n

    return _n(x)


def maybe_set_num_verified(n: int) -> None:
    global _NUM_VERIFIED
    _NUM_VERIFIED = n
