#!/usr/bin/env python3
"""D1 PP 半层切分: 边界交接通信量核算（fork 侧分析, 无 GPU 依赖）

估算 layer 20 劈点处每 decode step 需要跨卡交接的字节量,
对照 .34 已知传输速率(P2P ~52us/5KB, NCCL-SHM ~0.35-0.5ms/op),
评估 PP 原型的现实收益空间（对应 GitHub review #1 建议验证路径）。
"""
# .34 模型已知配置（DeepSeek-V4.1-Flash-1214）
HIDDEN = 5120
MHA_HEADS = 64
HEAD_DIM = 512
QK_ROPE_HEAD_DIM = 64
N_ROUTED_EXPERTS = 384
MOE_INTER = 2304
EXP_PER_TOK = 6

def bytes_of(x): 
    # BF16 2B / 原始注意力 payload
    return x * 2

def boundary_payload_decode_step(bs=1):
    # 半层 PP 在两段边界 (layer 20) 交接的主要数据:
    # 1. hidden_states  (BS x HIDDEN x bf16)
    hs = bytes_of(bs * HIDDEN)
    # 2. KV 部分: attention 输出在前段, 后段继续 - 但 KV 是按层算的, 层内不出;
    #    实际跨卡交接是 hidden + 稀疏 index 元数据
    # 3. moe topk index (BS x exp_per_tok x int32) x 2 (保留双份)
    idx = bs * EXP_PER_TOK * 2 * 4  # int32
    # 4. 若需传中间 gating 分数
    gate = bs * EXP_PER_TOK * 2 * 2  # bf16
    total = hs + idx + gate
    return {"hidden_bs1": hs, "index_bytes": idx, "gate_bytes": gate, "total_bytes": total}

def main():
    for bs in (1, 2, 4, 8):
        p = boundary_payload_decode_step(bs)
        # .34 P2P 速率: 5KB ~ 52us (早期 microbench); 标称线性外推过小则饱和 ~
        kb = p["total_bytes"] / 1024
        p2p_us = max(52, kb / 5 * 52 )   # 5KB->52us
        shm_us = 500  # NCCL-SHM 固定 ~0.35-0.5ms/op
        print(f"bs={bs}: payload={p['total_bytes']}B ({kb:.1f}KB) | P2P≈{p2p_us:.0f}us | SHM≈{shm_us}us | 省={(shm_us-p2p_us)/1000:.2f}ms/step")
    print("\n对照: decode 当前 87 op/step x ~0.35ms = 30ms/step; PP 把每步降到~1 交接")
    print("本核算: 单次 boundary 交接仅 ~10-80KB(P2P sub-0.1ms) => PP 交接本身不是墙,")
    print("墙在串行依赖与 load 不均衡(两段各自 87/2 op)。收益主要来自 2 卡并行半层计算,非通信节省。")
    print("=> 呼应 #1 review: PP 的收益需实测(load balance/调度),不能仅凭通信量下降断言。")

if __name__ == "__main__":
    main()
