# D1 PP 半层切分实现缺口清单（fork 侧读码结论, 2026-12-26）

## 已确认的存量 PP 支持
- make_pp_layers 已含（utils/common.py, .34 版已同步）
- deepseek_v4.py 大量 pp_group 分 rank 逻辑（is_first/is_last/world_size）
- PPMissingLayer 已含（layers/utils/common.py）

## 未接线（D1 落地必须补）
1. `deepseek_v4.py:3988`: assert pp_group.world_size==1, "pre-mix hand-off across PP is not wired"
   → pre-mix（hybrid cross?）握手未实现, PP>1 直接 assert 崩
2. `:4293` 同受限: pre-mix 相关路径假设 pp==1
3. `:4685` load/predict? 假设 pp==1
4. KV/Index source layer 跨段：candidate_source_layer_id=20 恰好是切分点, 但 KV 归属需明确前半段管 .0-19 的 KV, 后半段管 20-39；source layer 读来自另一段 → 需跨界 KV 读取
5. nextn/dspark 归属：second 段含 nextn(32层), 首段只有 ffn → load 不均衡（首段 20 层 vs 尾段 20+nextn）
6. engram/indexer 在 boundary 的交接（ke 已见的 replay_tail/EngramLayout）

## 实现顺序建议（维护窗）
A. 先让 pp_size=2 能过编译/加载（补 pre-mix assert 为条件化）
B. 用 0.5.23 原生 single-device pp test 验证 make_pp_layers 分段正确
C. 处理 KV source 跨段读取 + nextn 归属负载（可先用 20/20 不看 nextn 平衡）
D. eager 对拍（vs TP2 基线）→ graph → soak
每条对应 GitHub #1 review 的验证项（切分点 16/20/24、mHC/KVsource/Indexsource/DSpark/NextN 交接、显存归属、跨卡传输）
