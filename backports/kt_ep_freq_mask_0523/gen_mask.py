"""Generate frequency masks from /tmp/kt_routing_counts.pt for a per-layer kge budget.

Usage: python3 gen_mask.py <kge> [routing.pt] [out.pt]
"""
import sys, torch

kge = int(sys.argv[1]) if len(sys.argv) > 1 else 20
rpath = sys.argv[2] if len(sys.argv) > 2 else "/tmp/kt_routing_counts.pt"
out = sys.argv[3] if len(sys.argv) > 3 else "/tmp/kt_expert_mask_k%d.pt" % kge
data = torch.load(rpath, map_location="cpu", weights_only=False)
logs = data["logs"]
num_layers, num_experts = 40, 384

counts = torch.zeros(num_layers, num_experts, dtype=torch.int64)
for layer, ids in logs:
    for e in ids:
        if 0 <= e < num_experts:
            counts[layer, e] += 1

mask = torch.zeros(num_layers, num_experts, dtype=torch.bool)
ltog = torch.full((num_layers, num_experts), -1, dtype=torch.int32)
gtol = torch.zeros(num_layers, kge, dtype=torch.int32)
coverage = torch.zeros(num_layers, dtype=torch.float32)
for l in range(num_layers):
    c = counts[l]
    if c.sum().item() == 0:
        # unused layer -> fall back to first kge
        sel = torch.arange(kge, dtype=torch.int64)
    else:
        sel = torch.topk(c, k=min(kge, num_experts)).indices.sort()[0]
    mask[l, sel] = True
    ltog[l, sel] = torch.arange(len(sel), dtype=torch.int32)
    gtol[l, :len(sel)] = sel[:kge].to(torch.int32)
    if c.sum().item() > 0:
        coverage[l] = torch.topk(c, k=min(kge, num_experts)).values.sum().item() / c.sum().item()

torch.save({"mask": mask, "logical_to_gpu": ltog, "gpu_to_logical": gtol,
            "counts": counts}, out)
print("kge=%d saved %s" % (kge, out))
print("mask sum/layer: min=%d max=%d" % (int(mask.sum(dim=1).min()), int(mask.sum(dim=1).max())))
print("avg routed coverage/layer: %.2f%%" % (coverage.mean().item()*100))
# global coverage
denom = int(counts.sum())
tot = 0
for l in range(num_layers):
    if counts[l].sum().item():
        tot += int(torch.topk(counts[l], k=min(kge, num_experts)).values.sum().item())
print("global routed coverage: %.2f%%" % (tot/denom*100))
