# D1: 引擎级 PP 半层切分设计（2026-12-26, 阶段:设计）

## 目标
.34 (TP2, H100-PCIe, aarch64 无 NVLink, NCCL host-SHM 强制)
decode 墙 = ~87 cross-rank AllReduce/step × ~0.35-0.5ms ≈ 30-34ms/step → 单流 22-25 tps
PP 半层切分把每步串行 collective 压缩到 ~1 次 rank 交接 → step → ~8-15ms → 60-120 tps

## 劈点依据（现役 config）
- num_hidden_layers=40, candidate_source_layer_id=20, nextn=32层
- **layer 20 是天然对半劈点**: GPU0 跑 layer 0-19, GPU1 跑 layer 20-39 + nextn/indexer 侧
- KV source / index source layer ids 需在切分处做张量交接

## 结构
- 每 GPU 持有半层权重（BF16 混合, MoE 专家 MXFP4 随层）
- 层间仅 1 次激活交接（hidden_states + KV/index 元数据）
- 每步 cross-rank collective: 87 → ~1（层内 TP 全消, 只在层边界 reduce）
- 原 TP2 的 attention/dense reduce 全在各自 GPU 本地完成

## 预期
- decode 30ms → ~8-15ms/step → 服务器口径 ~60-120 tps（单用户 40+ 达标）
- prefill 长上下文: 双卡并行半层, 吞吐 ~2×（受限于最慢半+交接）

## 依赖 / 风险
- 码落 sglang-zw fork: deepseek_v4.py, deepseek_v4_boundary.py, layers/layer_boundary/**,
  attention/deepseek_v4_backend.py, PP managers (尚未在 fork main)
- 需数值 golden 对拍（24/24 门禁流程, wuyi kernel 域）
- nextn/dspark 与 indexer 跨半层归属需重新设计
- 全 TP2→半层切分需新 backbone 实现, 大工程, 放 fork 副本 A/B, 非现役

## 现状 flag
- 属代码级工程(C类), fork 侧零影响现役; 当前 .34 满负载无关
