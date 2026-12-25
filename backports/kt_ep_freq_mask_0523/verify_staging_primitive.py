# Verify kt_ep_wrapper.py (792L: freq-mask + routed-recorder + dual-stream staging)
# imports cleanly in real sglang+kt env, and the staging primitive
# (SharedStagingBuffer + cpu_stream + event) is numerically equivalent on CUDA.
# Run on a machine that has kt-fn env + a FREE gpu (e.g. .31 GPU1):
#   CUDA_VISIBLE_DEVICES=1 <kt-fn>/bin/python verify_staging_primitive.py
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import importlib
import torch

m = importlib.import_module("sglang.srt.layers.moe.kt_ep_wrapper")
print("wrapper import OK; lines =", len(open(m.__file__).readlines()))
for attr in ["SharedStagingBuffer", "_get_or_create_shared_staging_buffer",
             "mask_and_remap_expert_ids", "mask_cpu_expert_ids",
             "_wz_rec_record", "_staged_flag_enabled"]:
    assert hasattr(m, attr), f"MISSING {attr}"

dev = torch.device("cuda")
sb = m.SharedStagingBuffer(64, 128, torch.float32, dev)
cpu_stream = torch.cuda.Stream(device=dev)
done = torch.cuda.Event()
x = torch.randn(16, 128, device=dev)
staging = sb.get_slice(16)
staging.copy_(x, non_blocking=True)          # main stream -> staging
cpu_stream.wait_stream(torch.cuda.current_stream(dev))
with torch.cuda.stream(cpu_stream):
    cpu_out = staging * 1.0                   # simulated CPU read of staging
    done.record(cpu_stream)
torch.cuda.current_stream(dev).wait_event(done)
out = x * 2.0 + cpu_out                       # simulated GPU apply + merge
torch.cuda.synchronize()
ref = x * 2.0 + x
assert torch.allclose(out, ref, atol=1e-5), "STAGING MISMATCH"
print("staging equivalence OK maxdiff", (out - ref).abs().max().item())
print("staged_enabled (flag absent) =", m._staged_flag_enabled())
print("ALL CHECKS PASSED")
