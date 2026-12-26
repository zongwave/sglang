# D2 P2P 传输 AB — 实测结论（2026-12-26, .31 aarch64 L40S GPU1/2）

对应 GitHub review #2 的 gate：*"单独的通信 microbenchmark 不足以作为合入依据；
小消息 microbenchmark 的收益不等于端到端 Decode 收益"*。

## 方法
- 平台：ARM aarch64 + L40S PCIe（与 .34 H100-PCIe 同主机类，NCCL 同为 host-SHM/socket 传输兜底）
- torch 2.14.1+cu130, kt-fn env；CUDA_VISIBLE_DEVICES=1,2, 2-rank nccl PG
- 每档 150 轮 + 30 warmup，cuda event 计时（含同步），报 p50/p95
- 三通道：NCCL all_reduce（基线）| D2 原型 peer_allreduce_2rank（dist.send/recv 对角交换+本地加）| raw P2P 理想融合（单次 cudaMemcpyPeer 2 半拷贝，仅探传输地板）

## 结果（fp32, p50 ms）
| size | NCCL allreduce | D2 send/recv | raw P2P 理想 | sendrecv/nccl | ideal/nccl |
|------|---------------|--------------|--------------|---------------|------------|
| 5KiB   | 0.730 | 1.207 | 0.490 | 1.65x(慢) | 0.67x |
| 256KiB | 0.737 | 1.230 | 0.495 | 1.67x(慢) | 0.67x |
| 1MiB   | 0.681 | 1.205 | 0.489 | 1.77x(慢) | 0.72x |
| 4MiB   | 0.713 | 1.233 | 0.501 | 1.73x(慢) | 0.70x |
数值对拍：D2 send/recv 逐轮 maxdiff≈0 vs NCCL（numeric_correct=Y），正确性无虞。

## 结论（钉死）
1. **D2 原型 `dist.send/recv` 在 aarch64+2×L40S 传输路径上比单次融合 NCCL allreduce 慢 ~1.7×**（范围限定，勿外推）。
   root cause：send+recv 各 1 次全量传输 = 2 跳，都走同一 host-SHM 地板（~0.7ms 级）；
   并未使用 cudaMemcpyPeer（52µs）路径。若用其替换 .34 的 87 个/step allreduce ⇒ decode 反而更慢。
   **结论范围（按 GitHub #2 独立审查补充）**：该结论只否定“当前 D2 实现/路径在 aarch64+2×L40S 相对融合 NCCL 的收益主张”，
   不扩展到“P2P 普遍无价值”，也不直接推断 H100/L20 上的结果（P2P 图内不可用是另一独立事实，
   不等于所有 GPU/驱动/架构组合均不可用）。重开条件=目标部署硬件 + 真 Decode Graph 内可用 + 端到端 AB 正收益。
2. **raw P2P 理论 ~1.4×（0.5 vs 0.7ms）真实存在**，但需入 CUDA decode 图；
   aarch64 图捕获对 P2P 会 `cudaErrorStreamCaptureInvalidated`（HANDOFF 12-25 实证，physical D2D copy 同样崩）
   ⇒ .34 decode 图内不可达。图外（eager/prefill）用 P2P 收益有限且非 decode 墙。
3. **裁决：D2 线（P2P 单边界 reduce 替换 NCCL）在 .34 上不再投入维护窗**。
   valide 的 87-collective 墙只能由 D1（PP 布局结构性消 collective）或 step 级通信隐藏（流水）攻击。
   本 AB 省下一次 ~12min 无效 .34 重启。

## 产物
- 本脚本 backports/d2_p2p_proto/ab_transport_2rank.py（.31 /tmp 复跑即可）
- 完整日志 /tmp/ab_*（.31）
