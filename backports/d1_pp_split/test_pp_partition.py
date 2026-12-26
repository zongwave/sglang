#!/usr/bin/env python3
"""D1: get_pp_indices 切分单元验证（纯 CPU, 无 GPU/分布式依赖）.

验证 40 层 (candidate_source=20) 在 pp_size=2 下:
  1. 默认均分: 20/20 (start=0,end=20 | start=20,end=40)
  2. SGLANG_PP_LAYER_PARTITION 自定义: 16/24, 24/16, 20,20
断言: 切分连续、覆盖 [0,40)、无需 PP>层数; 对标 GitHub #1 的切分点 16/20/24 候选。
"""
import os, sys

pas="inline"
# 直接内联读取 get_pp_indices 逻辑（避免拉起分布式）
def get_pp_indices(num_hidden_layers, pp_rank, pp_size):
    partition_list_str = os.getenv("SGLANG_PP_LAYER_PARTITION", None)
    if partition_list_str is not None:
        partitions = [int(l) for l in partition_list_str.split(",")]
        start_layer = sum(partitions[:pp_rank])
        end_layer = start_layer + partitions[pp_rank]
    else:
        base_layers = num_hidden_layers // pp_size
        remainder = num_hidden_layers % pp_size
        if pp_rank >= pp_size - remainder:
            partitions_without_extra_layer = pp_size - remainder
            start_layer = pp_rank * (base_layers + 1) - partitions_without_extra_layer
            end_layer = start_layer + (base_layers + 1)
        else:
            start_layer = pp_rank * base_layers
            end_layer = start_layer + base_layers
    return (start_layer, end_layer)

def check(num_layers, pp_size, partitions=None, label=""):
    old = os.environ.get("SGLANG_PP_LAYER_PARTITION")
    if partitions is not None:
        os.environ["SGLANG_PP_LAYER_PARTITION"] = ",".join(map(str, partitions))
    else:
        os.environ.pop("SGLANG_PP_LAYER_PARTITION", None)
    ranges = []
    for r in range(pp_size):
        s, e = get_pp_indices(num_layers, r, pp_size)
        ranges.append((s, e))
    if old is not None:
        os.environ["SGLANG_PP_LAYER_PARTITION"] = old
    else:
        os.environ.pop("SGLANG_PP_LAYER_PARTITION", None)
    # 验证连续
    ok = ranges[0][0] == 0 and ranges[-1][1] == num_layers
    for i in range(1, pp_size):
        ok = ok and ranges[i][0] == ranges[i - 1][1]
    sizes = [e - s for s, e in ranges]
    print(f"{label:28s} ranges={ranges} sizes={sizes} contiguous={'Y' if ok else 'N'}")
    return ok

fails = 0
fails += 0 if check(40, 2, None, "默认(40/2=20)") else 1
fails += 0 if check(40, 2, [20, 20], "partition=20,20 (layer20劈)") else 1
fails += 0 if check(40, 2, [16, 24], "partition=16,24 (#1 16)") else 1
fails += 0 if check(40, 2, [24, 16], "partition=24,16 (#1 24)") else 1
fails += 0 if check(40, 2, [10, 30], "partition=10,30") else 1
print("ALL OK" if fails == 0 else f"{fails} FAILS")
