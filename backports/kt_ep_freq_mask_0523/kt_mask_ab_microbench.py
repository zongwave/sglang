"""A/B test whether .31 kt_kernel C++ honors gpu_experts_mask in LLAMAFILE forward."""
import torch, time, os
from kt_kernel import KTMoEWrapper  # dynamic dispatch for LLAMAFILE

GGUF = "/data/models/dsv41-flash-1017/dsv41-flash-1017-bf16-mxfp4.gguf"
N_EXP, TOPK, HS, INTER = 384, 6, 5120, 2304

def make_wrapper(mask):
    m = torch.zeros(N_EXP, dtype=torch.bool)
    if mask == "all_false":
        pass  # all CPU
    elif mask == "all_true":
        m[:] = True  # all GPU -> CPU should skip everything -> fastest
    elif mask == "half":
        m[:N_EXP//2] = True
    w = KTMoEWrapper(
        layer_idx=0, num_experts=N_EXP, num_experts_per_tok=TOPK,
        hidden_size=HS, moe_intermediate_size=INTER,
        gpu_experts_mask=m,
        cpuinfer_threads=96, threadpool_count=8,
        weight_path=GGUF, chunked_prefill_size=4096, method="LLAMAFILE",
        max_deferred_experts_per_token=0,
    )
    t0=time.time(); w.load_weights(torch.arange(N_EXP, dtype=torch.int64)); print("  load_weights %.2fs" % (time.time()-t0))
    return w

def run(w, name, bs, iters=50):
    torch.cuda.synchronize()
    x = torch.randn(bs, HS, dtype=torch.bfloat16, device="cuda")
    # topk ids cycling; only ids in [0,32) so 'half' mask has GPU coverage for some
    ids_t = torch.randint(0, N_EXP, (bs, TOPK), dtype=torch.long, device="cuda")
    ids_t[:, :3] = torch.randint(0, 32, (bs, 3), dtype=torch.long, device="cuda")
    wgt = torch.rand(bs, TOPK, dtype=torch.float32, device="cuda")
    stream = torch.cuda.current_stream()
    # warm
    w.submit_forward(x, ids_t, wgt, stream.cuda_stream); torch.cuda.synchronize(); w.sync_forward(x, stream.cuda_stream); torch.cuda.synchronize()
    times=[]
    for _ in range(iters):
        torch.cuda.synchronize()
        t0=time.perf_counter()
        w.submit_forward(x, ids_t, wgt, stream.cuda_stream)
        torch.cuda.synchronize()
        out = w.sync_forward(x, stream.cuda_stream)
        torch.cuda.synchronize()
        times.append(time.perf_counter()-t0)
    times.sort()
    print("  %s bs=%d: median %.3f ms over %d" % (name, bs, times[len(times)//2]*1e3, len(times)))

if __name__ == "__main__":
    torch.cuda.init()
    print("GPU:", torch.cuda.get_device_name(0))
    for name in ["all_false", "half", "all_true"]:
        print(name)
        w = make_wrapper(name)
        run(w, name, 1, iters=30)
        w.clear_buffer_cache()
        del w
    print("DONE")
