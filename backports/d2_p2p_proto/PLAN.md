# D2 P2P 单 Boundary 原型 — 实施计划（等 wy 任务完成后执行）

## 目标
把 .34 上 decode 每层 2 个 NCCL-SHM allreduce 里, 选一个 boundary（attention 侧）换成
2-rank P2P peer reduce, 验证是否可绕过 host-SHM ~0.35-0.5ms/次 的地板, 迈向端到端 TPS 提升。

已知前提（.34 已证）:
- GPU2↔GPU3 P2P D2D 5KB ≈ 52µs（远快于 NCCL-SHM ~500µs）
- 但 P2P 在 CUDA Graph capture 内曾失败(cudaErrorStreamCaptureInvalidated, aarch64)
- decode CUDA graph (bs<=2) 是当前 decode 主路径

## 变更位置
- python/sglang/srt/models/deepseek_v4.py::_project_wo_b (line 3086) 的 attn_tp_all_reduce(o)
- 或 layer_boundary/ops.py::attn_tp_all_reduce (line 209)
- 替换: attention_tensor_model_parallel_all_reduce  → 自制 2-rank peer reduce
  (GPU2 peer memcpy + 本地相加; 或 cudaMemcpyPeerAsync + NCCL-free reduce)

## 关键设计决策
1. 首要验证: eager 路径（非 CUDA-graph）——先证明 P2P reduce 数值正确
2. 再 Graph Capture/Replay——若仍 capture invalidated, 则 P2P 只用于
   cuda-graph 外的路径(如 prefill/长 decode fallback), 以及作为 D1 PP 切分的跨界交接原语候选
3. 数值对拍: 与 NCCL allreduce 输出 maxdiff < 1e-5 (fp8/BF16 容差)
4. 测: payload 大小, P50/P95, GPU wait, 两卡 util, 端到端 decode TPS

## 验证矩阵（GitHub #2 要求）
- [ ] eager 数值正确 (vs NCCL allreduce)
- [ ] CUDA Graph capture 行为
- [ ] CUDA Graph replay 多轮一致性
- [ ] 长时间 soak (hang/非法访问/漂移/显存增长)
- [ ] 端到端 decode TPS vs NCCL-SHM 基线 (同硬件同 workload)

## 验收
数值正确 + Graph 稳定(或明确限定非-graph 路径) + 长时间可靠 + 端到端可重复收益
小消息 microbench 本身不作合入依据 (#2)

## 实施顺序
1. 等 wy .34 任务完成(需干净维护窗, 重启 ~12min)
2. fork 副本实现 peer reduce 原语 + 对拍脚本
3. 上 .34 H100 最小验证(eager) → graph → soak → 端到端
4. 对比结果落 #344 + zongwave fork commit
