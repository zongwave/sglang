# kt boundary collective fusion — 40+ tps 的下一刀（2026-12-26 flash-next）

## 问题（.34 实测）
decode step ≈31-33ms：TP1/GPU3 99%，~87 个跨 rank AllReduce/step × ~0.35ms(host-SHM 地板)。
trace（.34 探针）：`ncclDevKernel_AllReduce 1743 / cudaGraphLaunch 20` → **87.15/step**，
层内 ~2/layer（mHC 边界 + MoE post-experts 输出），40 层 + indexer/engram/lm ≈87。
目标 40+ → step 需 ~15ms → collective 数须 ~减半（87→~47 或更少）。

## 为什么是 2/layer（各层 reduce 的现状，已核代码）
1. **attention 输出 reduce 已 DEFER**（.34 CUDA）：
   `deepseek_v4.py::_project_wo_b`（:3072）——`defer_all_reduce=True`（= _is_cuda, :3110）时
   `wo_b(..., skip_all_reduce=True)` → 返回 `mhc.AttnOutput(o)`（:3091-3092），
   不在本层 eager 做 attn allreduce；AttnOutput 在 mHC 边界 combine 时"ride collective kernel"。
2. **MoE post-experts allreduce 不能跳**（serve 路径）：
   `srt/layers/moe/utils.py::should_skip_post_experts_all_reduce(is_tp_path=True)`
   = `should_skip_mlp_all_reduce()` OR `post_experts_output_is_complete(is_tp_path=True)`。
   `post_experts_output_is_complete` 当 `dwdp>1` / flashinfer-cutlass-fp4-allgather /
   **a2a backend ∈ {flashinfer, pplx, flashinfer_megamoe}** 才 True。
   **现役 `moe_a2a_backend='none'` ⇒ 恒 False ⇒ 每层必须一个 MoE 输出 allreduce。**

## 头寸（对应 HANDOFF「把每层 2 个 AllReduce 并成 1 个」）
- 使 MoE 输出"本地已完整"，从而省下每层 1 个 collective：
  - `_can_fuse_ffn_mhc`（deepseek_v4.py:3529）——`mhc.fused_mhc_tp_ok(mlp.tp_size)`
    + `not should_skip_post_experts_all_reduce(is_tp_path=True)` + `not _shared_expert_tp1`
    + `mhc.can_fuse_post(hc_cfg)` + `a2a_backend.is_none()`。
    若走通：MoE 的 post-experts sum 融进下一个 norm/边界 combine → 该层 2 reduce → 1。
  - 或把 `moe_a2a_backend` 切到 flashinfer combine 系（改 serve 配置）→ `post_experts_output_is_complete=True`
    → MoE reduce 可跳 → 同样是 2→1。风险：kt MoE 栈与 flashinfer a2a combine 的兼容性未验。
- 保守估计：87→~47/step → step ~15-16ms → **理论 ~60+ tps**（.34 H100）。
- 不在 .31 外推（.31 计算瓶颈，collective 不占主导），但**正确性/计数 gate 可在 .31 验**。

## A/B 实验协议（下个 .31/.34 窗口，按 golden gate 纪律）
1. 现役 TP2 基线：先跑 decode 探针（file-flag profiler, /home/ft/kt34/wz_decode_prof.flag）
   数 collective/step → 确认 87 在本配置复现；留 golden snap（acc_probe snap_serials）。
2. 候选 A：`--moe-a2a-backend flashinfer`（或对应启动开关）重测：
   count、golden（必须 PASS）、decode 吞吐三连。
3. 候选 B（改码，fork）：使 `_can_fuse_ffn_mhc` 生效——逐个解除 gate 后 A/B；
   每步 golden 不 PASS 即回滚。
4. 判定：golden PASS 且 count 减半且 decode 提升 → 才上 .34。
   数字必须带 log/产物路径（.34 boot_*.log + trace json + snap_*.json）。

## 代码锚点（fork/backports 侧可改面）
- deepseek_v4.py: `_project_wo_b`(:3072~3094), `_can_fuse_ffn_mhc`(:3529), defer_all_reduce(:3110,:3582)
- moe/utils.py (site-packages 版): `should_skip_post_experts_all_reduce`, `post_experts_output_is_complete`
- 环境：现役 `moe_a2a_backend=none`（server_args）、`--disable-custom-all-reduce`、`--disable-shared-experts-fusion`
- 注意：fork sglang-zw main 只跟踪部分文件（.34 生产文件在 site-packages, md5 66ae2021 系），
  改码以 site-packages 单文件 drop-in + 备份（deploy_d1_patch.sh 范式）为准。

## 状态
- 未做真机实验（.31 基线在恢复 / .34 无窗）。
- 与 D1-pp2 对比：本方案留在 TP2，无 pipeline/engram 跨 rank 语义问题 ⇒ golden gate 干净，EV 更高。

## 候选A实测（2026-12-26 14:0x UTC，.31 快速 args 门禁）— ❌ 关闭
- 尝试 `--moe-a2a-backend flashinfer`（TP2, GPU6,7/30001, run31_candA.sh）→ **启动 40s 内被 args 校验拒绝**：
  `AssertionError: Flashinfer MoE A2A requires --attn-dp-size equal to --tp-size (except Muse Spark TP4/EP4/TP8/EP8)`
  （srt/arg_groups/moe_hook.py handle_a2a_moe @ :475；现役 attn_dp=1, tp=2）
- **含义**：flashinfer a2a 要 attn_dp_size==tp_size=2 ⇒ 等于切到 **DP-attention 架构**（token 分片+跨 rank KV/一次性交换），
  不是"纯配置"，改动面/风险≈重新设计并行布局；且本机 host-SHM 无 NVLink，a2a 的 token 交换可能同样贵。
- **结论**：候选A（a2a 系）在本部署不可用，闭。候选B（`_can_fuse_ffn_mhc` fused-MoE，留在 TP2 + a2a=none）仍唯一。
- 产物：/home/ft/kt31/candA_20261226_135655.out（assert 全栈）+ run31_candA.sh
