#!/usr/bin/env python3
"""count collectives per decode step from torch.profiler traces
(dump from .34 decode path: /tmp/wzdecode/trace_r?*.json)
Usage: count_collectives.py <trace.json>
"""
import json, sys, re
from collections import Counter

def main(path):
    with open(path) as f:
        data = json.load(f)
    # handle both torch profiler export format v1 / chrome trace
    events = data if isinstance(data, list) else data.get("traceEvents", data.get("events", []))
    # torch.profiler.tensorboard_trace_handler / .export_chrome_trace → {"traceEvents":[...]}
    if not events and isinstance(data, dict):
        events = data.get("trace", {}).get("traceEvents", [])
    c = Counter()
    graph_launch = 0
    for e in events:
        name = e.get("name", "")
        if "ncclDevKernel_AllReduce" in name:
            c["nccl_allreduce"] += 1
        elif "nccl" in name.lower():
            c["nccl_other"] += 1
        elif "cudaGraphLaunch" in name or "cudaGraphKernelLaunch" in name:
            graph_launch += 1
        elif "all_reduce" in name or "allreduce" in name.lower():
            c["py_allreduce"] += 1
    total = sum(c.values())
    print(f"file={path} events={len(events)} graph_launch={graph_launch}")
    print("collectives:", dict(c))
    if graph_launch:
        print(f"per-step ≈ {total/graph_launch:.2f}  (graph launches={graph_launch})")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(1)
    main(sys.argv[1])
