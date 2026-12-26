# D2: decode collective 削减 — 落点分析（2026-12-26）

目标: .34 (H100×2, aarch64, NCCL host-SHM) 上 decode 墙 ~87 AllReduce/step ≈ 30ms
根因账目: 87 ≈ 40层×2(attn+ffn 边界) + indexer/engram/dspark/lm

## 关键修正（对 0.5.23 layer_boundary 的实证结论）
compute 层已撤 reduce（DeepseekV4CudaDecoderLayer: wo_b.reduce_results=False +
mlp.reduce_results=False + defer_all_reduce=True），统一交 layer_boundary:
- attn 侧: _project_wo_b → mhc.AttnOutput → boundary read (_reduce_update_read /
  _tp_sum_with_residual_read) 与下一层 ffn input-norm 融合
- ffn 侧: MoE post-experts reduce（should_skip_post_experts_all_reduce），
  can_fuse_post 可再并入 HC post

=> 每层 2 collective 是 TP 数据依赖串行结构，非冗余; 原版已深度融合(norm+AR)。
   "87→47 merge" ≠ 简单合并。

## 可执行减半路径（按收益排序）
A. decode 多步流水隐藏 2 个 collective（prefill-decode overlap / step pipeline）:
   墙 30ms → max(compute, 关键comm)。中高收益/低风险。取证: /tmp/wzdecode trace。
B. count 削减: hybrid-swap/short-conv 等层跳过 full-TP reduce（replay_tail 已见代码）。
   87→~67（-20%）。中收益/代码深。
C. 单 rank peer reduce 替换边界 2-rank NCCL-SHM（P2P D2D 52µs/5KB 已测）:
   单次 0.35ms→0.1ms，87 合计 30ms→~9ms → 60+ tps。最高收益/最高风险(P2P入图曾崩)。

## 产物
- count_collectives.py: 解析 trace.*.json 里的 ncclDevKernel_AllReduce 计数脚本（替代手工 grep）
- 分析依据: HANDOFF.md + /tmp/wzdecode/trace_r?_*.json + #344 Redmine journal

## 运维缓解（无需改代码即可用）
- /health 长 prefill 饿死: 现役 wy 任务超长 prefill 期间 /health 排队超时（已确诊为"health 生成请求排队"预期行为）。
  官方 env `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false` → /health 直返 200（跳过生成）。
  默认 True（发 1-token 探活）。维护窗重启可加（run_server_34.sh）。代码已含（http_server.py:501）。
