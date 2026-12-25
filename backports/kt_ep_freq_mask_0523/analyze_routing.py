import torch, sys, json
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/kt_routing_counts.pt"
data = torch.load(path, map_location="cpu", weights_only=False)

logs = data["logs"]
print("total labels (layer, ids):", len(logs))
print("routed instances total:", sum(len(ids) for _, ids in logs))

num_layers = 40
num_experts = 384
counts = torch.zeros(num_layers, num_experts, dtype=torch.int64)
for layer, ids in logs:
    for e in ids:
        counts[layer, e] += 1

# per layer total
layer_totals = counts.sum(dim=1)
print("\nper-layer routed counts: min=%d max=%d mean=%.1f" % (layer_totals.min().item(), layer_totals.max().item(), layer_totals.float().mean().item()))

# coverage for different kge (per-layer top-kge) — same semantics as what we'd place on GPU
print("\n=== coverage vs per-layer kge (share of routed slots covered) ===")
for kge in [8, 10, 16, 20, 24, 32, 48, 64, 96, 128]:
    covered = 0
    denom = int(layer_totals.sum().item())
    for l in range(num_layers):
        c = counts[l]
        if c.sum().item() == 0: continue
        topk_vals = torch.topk(c, k=min(kge, num_experts)).values
        covered += int(topk_vals.sum().item())
    print(f"  kge={kge:4d}: coverage {covered/denom*100:6.2f}%")

# Global frequency (generate_gpu_experts_masks semantics: top-kge across ALL layers)
print("\n=== global top-k across layers ===")
flat = counts.view(-1)
order = torch.argsort(flat, descending=True)
for frac in [0.05, 0.10, 0.15, 0.20, 0.30, 0.40]:
    k = int(frac * num_layers * num_experts)
    covered = int(flat[order[:k]].sum().item())
    print(f"  top {frac*100:4.0f}% of expert-slots ({k}): coverage {covered/flat.sum().item()*100:6.2f}%")

# Per-layer top-kge expert IDs (first few layers)
print("\n=== top-20 experts per layer (samples) ===")
for l in [0, 5, 10, 20, 30, 39]:
    c = counts[l]
    topk = torch.topk(c, k=20).indices.cpu().tolist()
    print(f"  layer {l}: {topk}")

torch.save({"counts": counts, "num_layers": num_layers, "num_experts": num_experts}, "/tmp/routing_counts_aggregated.pt")
print("\nsaved /tmp/routing_counts_aggregated.pt")
