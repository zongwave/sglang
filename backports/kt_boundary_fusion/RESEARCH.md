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

## 候选B 定论（2026-12-26 14:2x UTC）— fused-post 是 Blackwell-only，本机不可达
- `fused_mhc_tp_ok(tp_size)` = tp_size ∈ (2,4) ⇒ **TP2 满足**。
- `can_fuse_post(cfg)`（deepseek_v4_mhc.py）要求：
  `get_platform().is_blackwell AND pre_from_prev AND mult==4 AND hidden==5120 AND attn_dp==1 AND not cp_prefill`
  ⇒ **`is_blackwell` 是硬门**：
  - .34 = H100 = Hopper sm90 (9,0) → is_blackwell=False
  - .31 = L20 = Ada sm89 (8,9) → is_blackwell=False（实测 torch capability (8,9)）
  ⇒ `_can_fuse_ffn_mhc` 恒 False ⇒ MoE post-experts 独立 allreduce（每层第 2 个 collective）无法融合。
- **给 wuyi 的候选B实现面**：为 **sm90/sm89 新增 fused-post kernel**（现 fused_mxp8 producer 等只走 Blackwell），
  或把 MoE post-experts sum 以 AttnOutput 同款 defer 机制并入边界 combine（把每层第 2 个 reduce 延到层末与 attn 合并）。
  属 kernel/boundary 生产实现（wuyi 域），F1 工程，非配置开关。

## 终局收敛（软件空间，已全部带证据）
| 杠杆 | 阻断点（证据） |
|---|---|
| D1/PP2 | golden FAIL + .31 更慢（engram/pre-mix 语义） |
| 候选A flashinfer a2a | args 拒：attn_dp==tp（DP-attention 架构） |
| 候选B fused_mhc_tp | Blackwell-only can_fuse_post，H100/L20 不可达；需 sm90 fused-post kernel |
| DSpark | kt draft MoE 128v384 维度不兼容 |
| custom-AR / P2P 图内 / TP1 / mask / staging / deferred | 均实测关闭（崩/无效/不支持） |
| 硬件 NVLink | 消除 host-SHM allreduce 地板（非软件） |

40+ 现实路径（非配置）：(a) sm90 fused-post kernel（wuyi）；(b) .34 安静窗 nsys 归因/rank 重均衡；
(c) 硬件 NVLink/IB。当前资源下无可执行配置杠杆，目标保持 active。

## 候选B 再收敛（2026-12-26 14:4x UTC）— 不是 Blackwell-only！H100 可达，补丁已备
- 复核 kernel 层架构门（此前"Blackwell-only"结论过悲观，修正）：
  - `mhc_post_split_h` = **Triton kernel**（arch 可移植，非 Blackwell）
  - `all_reduce_mhc_post_combine_norm` = **cluster SM90+**（`require_cluster_launch_arch` = `cuda_arch.major>=9`，H100/sm90 满足）
  - mHC 层已内建 `hopper_fused`/`hopper_fused_stats`（is_sm90 分支）——H100 上 fused stats/pre 已在跑
  - 真正的排他只剩 `can_fuse_post` 的 `is_blackwell` + `post()` 里 `mhc_post_split_h` 分派的 `is_blackwell` → **像保守上限，非硬 kernel 限制**
- **已备补丁（env-gated 默认 off，生产零影响）**：`deepseek_v4_mhc.py`
  `can_fuse_post` + `post()` 的 mhc_post_split_h 分派从 `is_blackwell` 放宽到 `(is_blackwell or (is_sm90 and SGLANG_WZ_HOPPER_FUSED_POST=1))`。
  fork md5 0fa25757→05bbfbed（+12/-2）。未验证（需 H100）。
- **.34 窗口测试协议（golden gate 优先）**：
  1. E0 基线 snap（已有 snap_tp2_baseline 为 .31 参考；.34 需重打）+ decode 探针数 collective（87 复现）
  2. 部署本补丁到 .34 site-packages（deploy 范式，备份）+ `SGLANG_WZ_HOPPER_FUSED_POST=1` 重启
  3. 判据：boot + golden logprob PASS（cmp_serials）+ decode collective 数 87→~47 + decode 提升
  4. 风险：kt MoE runner 的 `MoEOutput` 非 `FlashInferTrtllmDeferredFinalizeOutput` ⇒ 融合路径可能不 engage
     （count 不降/输出错即回滚，回滚 = 去 env + 还原备份）
- 关键未知（窗口实测定）：kt 的 MoE 输出是否能进 `run_moe_post` 的 deferred-collective 分支。

## B 补丁 .34 实测定论（2026-12-27 00:2x UTC）— golden PASS 但 collective 未降，回滚
- 部署：deploy_b_patch.sh apply（md5 05bbfbed + env）→ boot OK（boot_b_20261227_001508_34.log）。
- **golden**：cmp e0_b34 vs b_fused = **VERDICT PASS（4/4，token 100% 一致，max_lp=0.0000）**。
- **collective 计数**（decode 探针，trace_r?_2912790.json）：
  AllReduce 1660/20 = **83/step**（E0=84）+ AllGather 1/step → **未降**。
  `_mhc_post_split_h_kernel` 1600/20=80/step 已生效 ⇒ fused post 计算路径 engage，但**comm 结构没变**。
- **吞吐**（fast bench）：avgITL 42.5/38.4ms（含 fresh-boot 因素）vs E0 31.6/32.3ms → **反降方向**。
- **根因（决定性）**：`run_moe_post` 的 deferred-collective 分支要求
  `is_deferred_finalize(out.routed)` = `FlashInferTrtllmDeferredFinalizeOutput`；**kt MoE runner 不产该类型**
  ⇒ MoE post-experts allreduce 仍走 plain post（独立 allreduce），融合无法 engage。
  存档 gate 只是让 fused post *计算*（mhc_post_split_h）生效，不改 comm。
- **结论：B 路线在本 kt 栈达不到 40+；已 revert（.34 回 0fa25757 + 去 env，重启基线 boot_base_20261227_003026_34.log）。**
- 若继续该方向：需让 kt MoE 输出接入 deferred-finalize 融合 collective（runner/kernel 集成，wuyi 域）。

## 决定性根因：custom-AR 在本栈全体被禁 = expandable_segments VMM + cudaIpcGetMemHandle（2026-12-27 00:5x UTC）
- **现象**：`--disable-custom-all-reduce` 是 .31/.34 kt 栈默认（RUN/run31/run34 脚本都带）；曾两次启用 custom-AR
  （boot_car_20261225_153006.log）在 decode CUDA graph 捕获期崩：`get_graph_buffer_ipc_meta` → `cudaIpcGetMemHandle`
  `RuntimeError: invalid argument`，`custom_all_reduce.cuh:614`。
- **根因（已 100% 实证）**：run_server_34.sh 设 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（torch 2.14.1+cu130）。
  expandable_segments 使 torch 所有张量走 **CUDA VMM（cuMemCreate/cuMemMap）**；torch 自己的 IPC（`_share_cuda_()`/
  `cuMemExportToShareableHandle`）能导出，但 custom-AR C++ 用的是 **CUDA runtime API `cudaIpcGetMemHandle`**，
  **对 VMM 内存返回 cudaErrorInvalidValue("invalid argument")**。
- **决定性 probe**（.34 H100, PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, /tmp/ipc_final.py）：
  `torch._share_cuda_()` = OK；`cudaIpcGetMemHandle(64MB VMM ptr)` = `err=1 invalid argument`。
  对照（无 expandable_segments，2MB~1GB）＝全部 IPC OK。
- **杠杆含义反转**：HEADOFF 之前把 custom-AR 判为"崩/不可用"（两复现）——实际是 VMM+expandable 配置所致，非主机能力缺失。
  P2P 基础（cudaDeviceCanAccessPeer=True、裸 D2D 5KB≈52µs）仍在 → 修掉配置后 custom-AR 有 ~3-5× allreduce 提速潜力
  （~350µs host-SHM → ~50-100µs PCIe P2P × 87/step ≈ 20-30ms/step 可省 → 理论远超 40+）。
- **验证实验**：run_server_34_carfix.sh = 去 `expandable_segments`(env 留空) + 去 `--disable-custom-all-reduce`（其余不动）。
  boot_carfix_20261227_005225_34.log。gate：boot 过解码图捕获（不再 cuh:614 崩）+ golden PASS + collective 计数大降
  （NCCL AllReduce 87/step → 接近 0）+ decode 吞吐 vs 基线 31-32ms ITL。
- 回滚：原始 run_server_34.sh（.wzbak_prod_* 已备份）。

## custom-AR 真机定论（2026-12-27 01:1x UTC，.34 实测）—— 修好了配置，但地板转移到 GPU3 方向性
- **carfix 启停成功**：去 expandable_segments（非 VMM）+ 去 --disable-custom-all-reduce → 开机事件
  `Registering 166 cuda graph addresses`（此前 cuh:614 崩点）+ golden PASS（4/4, tokrate=1.0, max_lp=0）+ 
  boot_carfix_20261227_005225_34.log。custom-AR 接入 NCCL 死因 = expandable_segments/VMM + cudaIpcGetMemHandle（见上）。
- **但 decode 仍是 ~31-32ms ITL（≈31 tps），未提速**。两 rank 探针 trace_r?_3148*.json：
  - cross_device_reduce_1stage 1660 次：GPU2(TP0) avg **38µs** ×83/step ≈ 3.2ms/step；
    GPU3(TP1) avg **270µs** ×83/step ≈ **22.4ms/step** → GPU3 100% 饱和 = 现在的墙（NCCL 时也是 GPU3 99%）。
  - 自定义-AR 的 1-stage 在 aarch64/PCIe 上仍受 P2P **方向不对称**地板（早前 microbench：r0≈2.4ms vs r1≈0.5ms）——
    一个方向 ~250µs 封死最小 reduce 每步开销；单改算法（2stage）预计无解（两头各读一次慢方向）。
  - TP0 worker 同时 ~1900% CPU（≈19 核，320/384 专家在 CPU，TP0 独占 CPU 专家 wrapper）。
  - 结论：单流 decode 墙 = GPU3 reduce 方向地板(~22ms/step) + TP0 CPU 专家，二者叠加 ≈32ms/step。
    **40+ 的下刀 = 合并 collective 数（87→≤60，每层 2→1）+ CPU 专家异步（--kt-max-deferred-experts-per-token）。**

## ★ 权威墙分解 + 50+ 可行性定论（2026-12-27 02:2x UTC，.34 实测 trace 逐事件统计）
- 用 carfix(custom-AR) boot 的 trace_r?_3148*.json 逐 step 统计真实 GPU kernel（cat==kernel 事件，严格归因）：
  * **GPU3(TP1)：每步 kernel 总时 25.5ms（塞进 23.9ms wall，重度重叠饱和）**；
    cross_device_reduce_1stage = **15.8ms/step（59 次 × ~270µs，占 GPU3 kernel 62%）** ← 唯一真墙。
    其余 ~9.7ms：sm90_fp8_gemm 2.3 / fused_moe 1.5 / attn 0.8 / hc_mix 1.3 / nvjet 0.6 / 其他。
  * GPU2(TP0)：每步 kernel 总时仅 **10.8ms**（reduce 只有 1.3ms，方向快 21µs/call）→ GPU2 半空闲。
  * 综合：aarch64/PCIe 慢方向（GPU3←GPU2）~270µs 是**硬方向地板**；1stage/2stage/改 rank 序都无法让
    GPU3 免付一次慢向（它必须收到 GPU2 的数据才能完成 sum）。83 减不过 59/step，59 主要是 **每层 MoE
    post-experts reduce（40/layer）+ attn(仅 4 个 kv_source 层) + 约 15 个 indexer/engram/misc**。
- **批量无法摊薄**（实测 bench34_conc.py）：conc1=26.5tps，**conc2 每流 18.2tps**（bs=2 step 不减调用数、
  每流更慢）、conc4 同 ~18.5；长 8k ctx 单流 30.6tps。→ 单并发 tps 与 batch 无关。
- **配置空间穷尽（本栈 kt）**：`post_experts_output_is_complete=True` 可跳 MoE post allreduce，但只在
  a2a∈{flashinfer,pplx,megamoe} 时成立；flashinfer 被 attn_dp==tp 拒（候选A已证），pplx 与 kt 自研
  CPU/GPU 专家分发不兼容（golden 必挂）。tms/instr 无其他开关。
- **50+ 判定**：单并发 50+ 需单流 step ≤~14ms（现 ~24ms GPU3 wall + ~7ms host）。墙=GPU3 reduce 15.8ms
  → 需把 reduce 降到 ~5ms（砍 ~2/3，即消除每层 MoE post reduce），这需要"本地完整 fused MoE/EP 语义"
  （当前 TP2 专家分置结构下无法配置达成）或对称快 P2P 的硬件（NVLink）。工程可行路径（wuyi 域，多 boot
  golden 周期）：fused-local-complete MoE 输出（本地 sum 完 + 边界一次 combine）——见 D1/B 之后的新一轮。

## ★★ 重大反转：GPU3 的 270µs 是 custom-AR kernel 开销，非硬件地板（2026-12-27 02:4x UTC）
- **D2D 双向实测**（.34 空闲窗口，/tmp/d2d_dir.py，2 proc）：
  gpu2 proc: push(gpu2→gpu3)=62µs pull(gpu3→gpu2)=56µs；gpu3 proc: push=65µs pull=64µs → **四个方向全 ~60µs、完全对称**。
- 而 trace 里 GPU2 cross_device_reduce_1stage avg 38µs、GPU3 avg 270µs；两 rank 同一内核、启动对齐（skew≈0us）。
  → **270µs 是 GPU3 侧 custom-AR 1-stage 内核执行开销**（疑 peer 16B 读未流水/8192 次×~0.4µs，或信号可以优化），
  不是 P2P 物理方向地板。之前"方向地板≈22ms 判死刑"结论作废。
- **含义**：把 GPU3 reduce 270µs→~60µs，GPU3 每步 kernel 25.5→~10ms，step→~14ms，外部 ITL→~19-20ms → **50+ 可达**，
  路径 = custom-AR 内核/算法优化（1-stage vs 2-stage；sgl-kernel 或 JIT 重编译）。测试：`SGLANG_CUSTOM_ALLREDUCE_ALGO=2stage`
  （config-only boot）或 standalone 微基准对比。
- 备选：若 2-stage 也慢，改 sgl-kernel `cross_device_reduce_1stage` 的 peer 读策略（更宽向量、更高 in-flight）。

## 2stage 负结果 + 新假设：decode 走 registered 慢路径（2026-12-27 03:4x UTC）
- 服务器 SGLANG_CUSTOM_ALLREDUCE_ALGO=2stage（boot_2stage_20261227_032529_34.log，golden 未跑）：
  快侧 19µs / 慢侧 **511µs**（trace_r?_4096*.json）= 2stage 更差；吞吐 47.9/41.5ms ITL(21-24tps) → 已回滚。
- → 服务器在-图 reduce 慢侧与算法无关（1stage~270µs / 2stage~511µs），是"registered 路径/图上下文"特有。
- ★ 新假设（代码锚点，custom_all_reduce.py）：decode capture 用 `_all_reduce_impl(registered=not tms_cudagraph)`。
  `registered=True` = `ops.all_reduce(fa,inp,out,0,0)`（走 buffers_ 查表 = 服务器慢路径~270µs on GPU3）；
  `registered=False` = `ops.all_reduce(...,buffer_ptrs[rank],max_size)`（unreg + 共享 scratch = standalone eager 实测 **78µs 对称**）。
  toggle = env `SGLANG_MEMORY_SAVER_CUDA_GRAPH`（→ self.tms_cudagraph=True → registered=False）。
- ★ 待 A/B：carfix + `SGLANG_MEMORY_SAVER_CUDA_GRAPH=1` → decode allreduce 走 unreg 快路径。期望 GPU3 reduce
  270µs→~78µs（15.8→~4.6ms/step）→ step ~14ms → 外部 ~19-20ms → **50+**。风险：图中 unreg 需 register_graph_buffers，
  golden gate 守护；若崩/错即回滚。
- 若 env 有副作用：单行 patch custom_all_reduce.py 强制 decode registered=False（site-packages 单文件，保留备份）。

## SGLANG_MEMORY_SAVER_CUDA_GRAPH=1（unreg 路径）实测负向（2026-12-27 04:1x UTC）
- boot_unreg_20261227_035316_34.log 起来（golden 未跑），decode 走 unreg（registered=False）路径
  （fast 侧 14µs，慢侧 median 19µs —— **baseline reduce 变快了！**），但慢侧 **avg 542µs、每步 reduce 30.6ms**：
  分布 1285 个<40µs + 196 个100-300 + 800 个300µs-1ms + 209 个>1ms(大异常间隔 2-18ms)。
- 吞吐稳 36.1-36.3ms ITL ≈ 27.5 tps（比基线 31 还差）。→ unreg 未胜，保留 registered 基线结论。
- **形态学结论**：快侧总是 ~14-38µs；慢侧的慢= **300µs-15ms 的同步耦合 stall（两 rank reduce 屏障互等，
  由 rank 周边计算/调度相位差传播）**，不是 reduce 计算本身（基线可达 19µs）。registered/unreg/1stage/2stage
  都改变不了这个耦合链。→ 50+ 的真障碍= decode 图里两 rank 的 reduce 屏障相位耦合，属 sync/调度层，
  非配置/算法可解；需 wuyi/kernel 或 rank 均衡（把 GPU2 半空闲算力用起来）。

## deferred-experts 实测 = 静默 no-op（2026-12-27 04:5x UTC）—— CPU 掩盖杠杆在本构建不可用
- `--kt-max-deferred-experts-per-token 2`（carfix 基础上，boot_def2b_20261227_042839_34.log）：
  golden 未跑即判（吞吐 26.7-28tps≈基线31低位、慢侧 reduce avg 408µs/max19ms 停滞依旧、
  **TP0 CPU 仍 ~1600%（16核）**、boot 无 deferred 标记）→ 参数被 launch_server 接受但 **LLAMAFILE 的 C++
  wrapper 静默忽略**（defer 逻辑在 kt_kernel C++ 的 ACL/NPU 路径，LLAMAFILE 方法未接）。
- 注：--help 确实暴露该 flag（CLI 注册无误）；def2 首败是脚本 `\ flag` 中间续行 bash 解析问题，非参数问题（已修）。
- **结论收敛**：2stage(unreg 更差)/unreg(30.6ms)/deferred(no-op) 三连负 → 慢侧 reduce 的 300µs-15ms 停滞
  与 CPU 专家无关、与算法无关、与 registered/unreg 无关。剩余解释 = **decode 图里两 rank custom-AR 屏障
  的相位耦合**（GPU3 每 reduce 到点后自旋等 GPU2 对侧；GPU2 侧总是在 13-38µs，GPU3 侧 19µs-median 但
  40% 落在 300µs-15ms）。要 50+/60+ 需 kernel/sync 层：摊开屏障、rank 重均衡、或给 kt_kernel 的 LLAMAFILE
  实现补上 deferred（C++ 工程，均 wuyi/ktransformers 域，多 boot golden 周期）。

## ★ 停滞根因钉死：GPU3 侧内核 peer 读慢（非 CPU/屏障等数据）（2026-12-27 05:2x UTC）
- 双向 trace 对齐（stall_align.py，def2b trace_r?_2934*.json）：
  GPU3 的 924 个 >300µs reduce（avg 997µs）配对 GPU2 reduce 只花 **avg 14µs / med 13µs**，且 GPU2 前置 kernel 间隙 avg **1µs**（无 CPU/空等）。
  → **GPU3 的停滞不是等 GPU2 数据/CPU（GPU2 早已 13µs 完成、数据就绪、无间隙），是 GPU3 侧内核自身执行慢**。
- 内核级定位（fork custom_all_reduce.cuh cross_device_reduce_1stage）：两 rank 同码、并行读各 dp.ptrs[0..1]，
  pre+post multi_gpu_barrier。GPU2 读 GPU3 buffer 快(14µs)，GPU3 读 GPU2 buffer 慢(~1ms) → IPC 打开的对端指针
  映射在 GPU3→GPU2 方向是慢路径（~1µs/访问×~1000 次），与 D2D(60µs)、standalone(78µs)、GPU2 侧(14µs) 矛盾。
- **判别实验（在途）**：carfix + CUDA_VISIBLE_DEVICES="3,2"（rank0=GPU3,rank1=GPU2）swap 角色：
  停滞跟着 rank1→算法角色问题（fork kernel 可修）；跟着 GPU3→物理 IPC 映射问题（需重开 peer / 缓冲布局）。
  产物：run_server_34_carfix_swap.sh（boot_swap_* 待跑）。

## ★★ 判别实锤：停滞是 custom-AR rank1 角色固有慢路径（非物理 GPU、可修）（2026-12-27 05:4x UTC）
- GPU 角色对调 A/B（carfix + CUDA_VISIBLE_DEVICES=3,2，boot_swap2_20261227_051612_34.log）：
  swap 后 rank0=GPU3 → reduce **14µs 快**；rank1=GPU2 → **561µs 慢**（trace_r?_5858*.json）。
  对照 carfix（rank0=GPU2 快 38µs / rank1=GPU3 慢 270µs）。
  → **停滞永远跟随 rank1，与物理 GPU 无关** = custom-AR 算法 rank1 角色的固有慢路径。
  swap2 吞吐 18-21.5tps（rank1 更慢，无益，已回滚）。
- 内核侧：cross_device_reduce_1stage 两 rank 同码（multi_gpu_barrier 对称 + packed_reduce 读各 rank buffer）；
  rank1 读 rank0 的 IPC 对端 buffer 走慢路径（~1µs/16B×~1000 ≈ 560-1000µs），rank0 读 rank1 快(14µs)。
  standalone（car_micro2，自建 IPC）双向对称 78µs → **服务器注册/图路径的 rank1 IPC 对端映射是慢的那一半**。
- 修法（sgl-kernel 域）：① init 时显式 cudaDeviceEnablePeerAccess 双向（LazyEnablePeerAccess 可能单向往回退）；
  ② 或 IPC 打开方式/顺序调整让 rank1 对端映射进快 P2P；③ 或内核把 rank1 的 peer 读改为 rank0 自读+推送。
  改后预期 GPU3 侧 reduce 270µs→14µs（15.8→~0.8ms/step）→ step~12-14ms → 外部 ITL~19-21ms → **60+**。

---

## [2026-12-27 06:4x UTC] 根因校正：单流墙 = TP0 独占 CPU-expert 宿主带宽，非 IPC/peer-read

### 推翻之前结论的理由（trace 逐事件对齐）
- carfix（rank0=GPU2/TP0, rank1=GPU3/TP1）与 swap2（rank0=GPU3, rank1=GPU2）里慢 reduce 永远在 rank1，且：
  - end-skew ≈ -1us（两端几乎同时收）→ rank1 的 reduce 是**提前到达 + barrier 自旋**等 rank0 数据；
  - slow 事件里 rank0 的 paired reduce gap=0（GPU2 无空闲）→ 不是 peer 读慢；
  - 双 rank 非 reduce 真实 GPU 算力几乎相等（deep_gemm 64.4 vs 65.2ms，微基准 P2P 对称 ~60us）。
- **rank0 为什么晚**：`kt_ep_wrapper.py::submit()` 首行 `if self.tp_rank != 0 or self.wrapper is None: return`
  → CPU-expert（320/层 LLAMAFILE）只在 TP0 宿主跑。TP0 每层负担 ~88MB fp4 权重读 → 单流 decode
  每层暴露 ~1ms 宿主时间（微基准 submit 0.51ms + sync 0.49ms），threadpool 8→32 不降（内存带宽墙）。
- step ≈ 40 层 × ~0.25-0.3ms 暴露 CPU + ~11ms GPU 真算 ≈ 24ms step → 31ms 外部 ITL。

### 新方向（优先级）
1. **(a) CPU-expert 按专家 ID 拆到 TP0+TP1 两个进程**（各算一半，TP1 CPU 现空闲）：改
   `kt_ep_wrapper.py` 让 tp_rank!=0 也建 LlamafileMoEWrapper（用子集 mask 只算自己的 CPU 专家），
   预期每层 expose 减半 → step ~16-18ms → 50+ tps。代码域=sglang python（zongwave fork），
   需跨 rank 的 CPU 专家划分 + 每 rank 独立 submit/sync + 权重按 rank 子集加载。
2. (b) 更多专家上 GPU：GPU free ~11GB，每专家/层 17.7MB×40L ≈ 0.71GB → kge 64→~80 上限（+16）。
   读取量 320→304 CPU 专家，收益 ~5%。（内存受限，非主刀）
3. (c) NUMA/CPU 绑核核对：TP0 ~1600% CPU（宿主 128 核、8 NUMA、GPU 在 NUMA1）——确认 LLAMAFILE
   worker 是否 pin 在 GPU 近端 NUMA；同一 **CPU 读写路径**是否还能提速（host 页表已 huge page 100%）。
4. 之前 IPC/peer-read 方向（sgl-kernel custom_all_reduce.cuh 重打 wheel）**不再投资**：它只修 rank1
   reduce 内核的 14→19us 计算，碰不到宿主带宽墙。

---

## [2026-12-27 07:1x UTC] CPU-expert 每层固定开销分拆（deferred/拆rank/线程数全 A/B 完结）
- kt_kernel 0.7.3 LLAMAFILE standalone（real mask, 5CPU+1GPU）：
  - CUDA submit+sync ≈1.0-1.1ms/层；纯 CPU forward 0.25ms → **~0.75ms = D2H staging + host-callback + sync 固定开销**。
  - KT_MOE_PHASE_TIMING：quant 10us + gateup 160-342 + down 84-160 + merge 19us（tp0 2块最重）。
  - CPU slots 1→6 全 ~1.0ms（固定开销，非带宽/非计算）；bs 1→32 → 0.45ms/token（固定开销随批摊）。
- A/B 全负向：跨 rank 拆（双进程各~1ms 并行不减）、deferred（1.09→2.59ms 负收益）、threadpool 8→9 / cpuinfer 96→192 无改善。
- 结论：单流墙 = TP0 每层 CPU-expert 固定开销 × ~40 层；**IPC 补丁不再投资**；
  修复方向=消减 staging/回调/sync 或跨层 pipeline（kt_ep_wrapper/kt_kernel 域）。
- 产物：.34 /tmp/cpu_{expert_bench,slots_test,batch_test,breakdown,phase_run,tp9_test,defer_probe}.py
  + benchmark_kt_ep.py（scp 自 fork）；trace carfix/swap2 json。

---

## [2026-12-27 09:3x UTC] .34 生产相位定论 + kge/tp9 双否决 + CPU-带宽墙（本轮）
- 生产相位（KT_MOE_PHASE_TIMING, boot_phase_20261227_072434_34.log）：
  tp0（512 行,QK_K=256×2 block）gateup=334.6µs + down=123µs ≈ 0.47ms CPU forward 墙；tp1-7（256 行）≈0.30ms；
  gateup ~34-39GB/s/分区 = DDR fp4 权重读带宽上界 → **CPU forward 带宽受限**（非计算）。
- **A/B 全否决**：
  1) threadpool_count=9（9×256 均衡计算）→ ITL 48.7/42.8/44.1ms(≈21-23tps) 更差（boot_tp9_20261227_074029_34.log）：
     相位 tp0-7 gateup≈211µs（均衡生效）但 tp8（第9分区落已占 NUMA）gateup=375µs+down=205µs 成新墙 → 8-NUMA 上 9 子池必争 DDR。
  2) kge 96/128 CLI → 启动 OOM 且无路由收益：kt_ep_wrapper `_init_kt_gpu_experts_masks` 以 /home/ft/kt34/kt_mask.pt
     （40×384, kge/layer=64, 频次型覆盖率 83.3%）为准，CLI `--kt-num-gpu-experts` 只扩 GPU 权重分配不改 mask
     → 白占显存（kge128 OOM 77GB used, boot_kge128_20261227_075848_34.log；kge96+mem0.55 亦崩）。
     要真调 kge 需 regenerated mask（backports/kt_ep_freq_mask_0523/gen_mask.py）+ 显存封顶 ~kge85；单路由早覆 83%
     已 ~1 CPU 专家/token，kge 再涨收益 <5%。
- **重建均衡切分（8×288，去 tp0 双 block）评估**：理论省 ~0.12ms/层(~15%)，但部署 .so（md5 6902fb1b）基于更近
  llama.cpp+补丁链（fork pin a94e6ff8 过旧；kvcache-ai c98733126 + KT_IQK_LEGACY_Q8/KT_MOE_PHASE_TIMING/KT_LLAMAFILE_TP_BLOCK 系），
  复现漂移风险高 + 需 golden；纯 config/dom 无此杠杆 → **不阻塞但不建议本轮重建**。
- **真实文本 vs 随机 token**（bench_realtxt.py, boot_restore6_20261227_082721_34.log）：txt≈38.6-39.6ms vs rand≈36.1-36.9ms，
  差异 <5% → 路由专家数不是吞吐主变量；固定 per-layer host 成本/CPU 调度主导。
- 现场：event_loop_overlap scheduler（enable_overlap=True），已加 site-packages 逐步计时（step_timing.log, file-gated）。

---

## [2026-12-27 10:3x UTC] scheduler 非瓶颈定论 + 生产态回滚（收官）
- site-packages scheduler.py event_loop_overlap 逐阶段计时（重启插桩实测, step_timing.log）：
  get_next_batch=0.1ms / run_batch=0.0ms(异步) / process_batch_result=0.2-0.4ms / sample=0ms ⇒ **loop 体 0.3-0.5ms，
  非 CPU 调度瓶颈**；ITL ~40ms = GPU decode step 墙（40 层 × [D2H→submit→GPU→sync(等 forward_one)→H2D→merge] 逐层 host-node 串联，
  forward_one 0.30-0.47ms/层 未被 GPU 隐藏）。env 被 sglang spawn 过滤（SGLANG_WZ_STEP_TIMING/KT_MOE* 到不了 scheduler），
  故逐层/逐步计时用 **file-sentinel**（/home/ft/kt34/*_enable）模式。
- 插桩已全部回滚：scheduler.py ← .bak_20261227_084713；kt_ep_wrapper.py md5=bbb7f963（原版）。生产 = boot_prodclean_20261227_102232_34.log（200, ~22-26tps 新起）。
- 结论终稿：.34 kt-sglang 单流 decode ~26-28tps 为 CPU-MoE DDR 带宽墙（forward_one 0.30-0.47ms/层, mask kge64 覆 83%, 真实文本≈随机）；
  50+ 本机不可达（模型 284GB/2×80GB 装不下 MoE）。增量路径：(a) regenerated mask kge~85(+5-10%)、(b) 均衡切分重建(~15%, wuyi 域, goldn gate)、
  (c) 硬件、(d) 聚合吞吐口径（conc2 ~36-40 agg）。

---

## [2026-12-27 11:0x UTC] kge85 mask A/B 收官——CPU-expert 计算/路由非墙驱动；墙=固定 host-node（软件空间终极判级）
- kge=85 频次 mask（覆盖率 83.3→88.5%, P(≥1 CPU/tok)≈0.77→0.52 → ~48% 层 0 CPU 专家）+ CLI kge85 同步：
  boot_kge85_20261227_104055_34.log, mask kge/layer=85, GPU 69.8GB/11.3GB free, 输出正确 PASS。
- 结果 vs kge64 基线（boot_prodclean_102232）：rand 34.7/36.5 vs 36.1/36.9ms（+0~4% 噪音）；txt 41.2 vs 38.6ms（no gain）。
- **定论**：即便 ~48% 层 0 CPU 专家（fast memset），吞吐不升 ⇒ **forward 计算(0.30-0.47ms/层)与专家路由数皆非墙驱动**；
  墙 = 固定 per-layer graph/host-node 串行开销（submit+sync host node ×2/层 + D2H×4 + H2D + merge + 层间序列化 ≈0.85-1.0ms/层）。
- 软件空间终极判级：config（kge/tp9/mem/threadpool/deferred）+ 路由（kge85）+ scheduler（loop 0.3-0.5ms）全穷尽均 ≤噪音；
  均衡切分重建(~15%)不达 50+。50+/60+ 单流本机不可达 → 需架构/硬件面。
- 生产态回滚：mask 还原 kge64 原版 + KGE=64 基线重启（boot_prodclean_20261227_105747_34.log）；kge85 mask 存 /home/ft/kt34/kt_mask_k85.pt 备用（部署须 KGE=85）。

---

## [2026-12-27 11:4x UTC] DSPARK 推测解码实测 = 硬阻塞（128v384 已实证）—— 50+/60+ 最后路径闭合
- 动机：kge85 证 CPU-expert 计算非墙驱动 → 固定 per-layer host-node 墙按"步"摊销 → DSPARK 一步多 token 可近翻倍 tps。
- 启动（boot_dspark_20261227_111742_34.log）：`--speculative-algorithm DSPARK --speculative-num-draft-tokens 6` 通过 arg 校验＋自推测探测
  （draft 权重捆绑 target checkpoint），模型构建崩：`RuntimeError tensor a(128) vs b(384) @ kt_kernel/experts_base.py:444 mask.copy_`。
- 根因：DSPARK 下 dspark_target_layer_ids=[37,38,39] 以 128 专家 dspark MoE 重建（deepseek_v4_dspark.py:595/785→deepseek_v2.py:753 FusedMoE），
  kt mask 全局 384 专家 → 不匹配。即"DSpark kt draft MoE 128v384 维度不兼容"（终局收敛表）实证成立。
- 修复= ktransformers LLAMAFILE 引擎支持变专家数层(128/384) + sglang 按层 mask/权重装配 + golden（wuyi 域多轮工程）；gamma=5 接受率未验。
- 判级：50+/60+ 单流单并发当前 .34 不可达（软件/config 空间终极穷尽 + DSPARK 硬阻塞）。需外部变化（更多 GPU/NVLink/更高CPU带宽）或引擎级 dspark 支持。
- 生产态：.34 恢复清洁 kge64 基线（boot_prodclean_20261227_113600_34.log）；DSPARK 试验脚本 run_dspark.sh/restart_dspark.sh 留档。

---

## [2026-12-27 13:4x UTC] 聚合吞吐最大化收官：conc8 扩批 + kge96 OOM 闭合（.34 两卡 H100）
- 承接前判（单流 26-28tps 不可达 50+），转向**聚合口径最大化**：固定 per-layer host-node 开销按并发批摊。
- **conc 扩批**（--max-running-requests 8 + --cuda-graph-max-bs-decode 8，A 型配置）实测真聚合（bench_agg.py AGG_TRUE，tokens/wall）：
  | 配置 | conc4 | conc8 | conc16 |
  |---|---|---|---|
  | kge64 + max2（原生产） | 41.6 | — | — |
  | kge64 + max8+bs8 | 37.2 | 41.0 | 46.2 |
  | kge85 + max8+bs8 | 41.2 | 45.4 | 46.2 |
  | kge85 复查（13:2x） | 40.3 | 44.7 | 46.0 |
  conc16 全部 → ~46 agg 双墙饱和（TP0 CPU ~99 核满 + GPU3 ~100%），产 /tmp/bench_agg.py 输出。
- **kge96 A/B（OOM 闭合，不可追）**：kge96 mask（覆盖率 90.7%）+ KGE=96 + conc8 启动
  （boot_conc8k96_20261227_132823_34.log），权重 48/48 加载+fp8 反量化完成 → 内存分配失败：
  `ValueError: Loaded weights leave no GPU memory for the KV cache under --mem-fraction-static=0.85. Raise above 0.924`。
  机理：0.85×80=68GB 静态预算被 kge96 专家上卡突破，KV cache 零头寸。kge 可上界=85（显存甜点），
  kge85→kge96 的收益线被 68GB 截断。回退：cp kt_mask_k85.pt kt_mask.pt (md5 35455b24) + restart_conc8k85.sh
  （boot_conc8k85_20261227_134152_34.log）。
- **裁定**：聚合口径收敛于 **kge85 + conc8 ~44-46 agg tps**（conc16 ≈46 双墙锁死）；kge96/104/112 不再追。
- 产物：run_conc8.sh / run_conc8_kge85.sh / run_conc8_kge96.sh / restart_conc8k85.sh / restart_conc8k96.sh（/home/ft/kt34/）；
  kt_mask_k{64,85,96}.pt 全留档；Redmine #344 journal 两连（kge96 试验启动 + OOM 阴性结论）。

### 补充：kge85+conc8 新起服务最终复测（2026-12-27 14:0x UTC）→ conc16 ≈50 agg tps
- kge96 OOM 回退（`cp kt_mask_k85.pt kt_mask.pt`，md5 35455b24）后重起 boot_conc8k85_20261227_134152_34.log，
  复测真聚合高于旧起平台：
  conc4=45.4 / 44.5；conc8=48.5 / 48.1；**conc16=50.1 / 49.6 / 49.9 / 50.0 / 49.8（独立多轮，真聚合复现）**。
- 单流 conc1=26.4 / 23.6 tok/s（真单流口径 ~26 上限与墙分析一致）。
- 双墙采样（/tmp/util_sust16.log）：TP0 cpu≈99% + GPU3 100%、GPU2 ~30% → 50 agg 为当前硬件双资源墙。
- **收敛裁定**：.34 两卡 H100 聚合口径 ~50 tok/s（conc16）、单流 ~26；kge85 为显存/带宽甜点上界（kge96 OOM 否决）。
  如需更高：更多 GPU 容量装 experts / NVLink / 更高 CPU 内存带宽（外部变化）。

---

## [2026-12-28 15:0x UTC] 新维度突破：prefill chunk 8192→16384，长 ctx prefill 减半（codex 主痛点）
- 历史优化全聚焦 decode；**prefill chunked-prefill-size 从未系统扫**。同 0.85ms/层 host 固定开销，
  chunk 越大每 token 摊越少 → 长上下文 prefill 吞吐随 chunk 大幅提升。
- 实测（kge85+conc8，只改 chunked-prefill-size=16384，--max-prefill-tokens=32768）：
  | 上下文 | chunk8192(旧) | chunk16384(新) | 提升 |
  |---|---|---|---|
  | 62K 冷 prefill | 279.5 tok/s (222s) | 586.9 tok/s (105.6s) | +110% |
  | 133K 冷 prefill (codex) | ~16.2min (972s) | 7.3min (439s)=282.4 tok/s | 减半 |
  - decode 未回退：conc1=26.5 / conc2=37.0 agg（与 8192 持平）。
- 意义：**codex 133K 会话重建 16min→7.3min**，直接响应"kt sglang 太慢不好用"。
- 待验：chunk=32768（boot_c32_20261228_150904_34.log）。产物 /home/ft/kt34/run_c16.sh+restart_c16.sh、longprompt_{64k,133k}.json。
### 最终生产验证（2026-12-28 16:3x UTC，干净 boot）
- 133K 冷 prefill 二次独立复测 445s/278.6 tok/s（首测 439s/282.4 一致），decode 不回退。
- chunk 收敛：16384 最优（24576 与 32768 均 OOM）。生产固化进 run_conc8_kge85.sh/restart_conc8k85.sh。

---

## [2026-12-28 18:3x UTC] decode 单流终极盘点 + KV 上限确认
- **KV 显存硬上限实测**：256K 输入被拒（`exceeds maximum allowed (140282 tokens)`）→ fp8 KV 在 0.85×2×80GB 下 ~140K 上限；codex 133K 接近上限（解释了为何 133K 是最常规模）。
- **decode 连续步**：`.34` server_args 无 `num_continuous_decode_steps` 字段、scheduler 无实现（fork 也未接入）→ 该路径在 .34 入口关闭。
- **cpuinfer 128 负向**（0.7 vs 24-28）确认 96 为正确值；threadpool8 正确。
- **最终闭环**：decode 单流 24-28 tps = .34 + kt LLAMAFILE 单 rank CPU 专家的架构墙；现役 32 flag 穷尽。wuyi 跨 rank CPU 专家分摊（规格已落 Redmine #344 供实施）是唯一路径。
- 现役最优确认：kge85+conc8+chunk16384+cpuinfer96+threadpool8，health 200，133K prefill 16→7.4min。

---

## [2026-12-28 19:4x UTC] DSPARK 自推测解码打通（128v384 修复）但验证步 CUDA-graph × kt MoE 冲突，4x 实测 → 回滚生产（关键探索记录）
- **动机**：decode 单流 60+ 的最后架构路径 = DSPARK 自推测（模型原生带 mtp 3 层 dspark_target_layer_ids=[37,38,39]，128 experts/层，gamma=5）——固定 per-layer host-node 墙按"步"摊销。
- **修复 128v384（本轮核心交付）**：dspark MTP 层 128 专家 vs kt mask/gguf 384 专家 → `experts_base.py:444 mask.copy_` 崩。修复 = `kt_ep_wrapper.py::create_kt_config_from_server_args` 在 speculative scope 直接 return None（dspark 层走原生 GPU mxfp4 MoE，权重来自 HF checkpoint `mtp.*`）。
  - 部署侧（.34 site-packages，bbox963 系）：`if get_flags().moe.in_speculative_scope: return None`（已备份 .bak_dspark_20261228）。
  - fork main（2550L 系）：FusedMoE 传 num_experts + mask 维度不匹配即跳过 → commit 8fd142440。
- **成果**：DSPARK 自推测**成功 boot + 输出正确**（E2E "OK" 实测通过）。模型 = DeepseekV4ForCausalLMDSpark，gamma=5，verify_num_draft_tokens=6，draft mem 6.82GB。
  - 启动 1472s（其中 target_verify CUDA graph capture 782s + draft_verify 191s + 权重 477s）——25min boot 是 DSPARK 的额外代价。
- **硬阻塞（性能）**：单并发即时 **0.7 tps**（ITL 296ms，比非 DSPARK 26 tps 慢 ~40×）！
  - 根因链：`Metadata glue-graph capture failed for key (1,'5','5')` —— `deepseek_v4_backend.py:2216 init_forward_metadata_dspark_draft_block` 在 torch.cuda.graph 语境下对 device tensor 做 `seq_lens.tolist()`（CPU<->CUDA copy during capture 非法）→ 全仓 eager metadata prep → verify CUDA graph 不生效 → 每 verify 步全 eager（6-token target 前向 × 40 层 kt host-node + draft propose + accept）≈ 数百 ms~s。
  - 本质：**DSPARK 的性能模型 = verify 整模型一次 CUDA graph replay；kt CPU-expert MoE 逐层 host-node 无法入图——两者架构性冲突**（与 DSPARK 12-27 的判断一致，只是从"构建崩"推进到"能跑但慢"）。
- **显存**：kge85 + draft → weights 91.7%（mem 0.918+ 才起步，KV≈0）；**kge64 + draft → 可用**（weights ~60GB，KV 富余）。draft 权重在 gguf 里没有（blk.0-39 仅 target），只能 HF mtp.* 上 GPU。
- **结论/建议**：DSPARK+kt 需 sglang 域多轮工程：(a) dspark draft-block 元数据 capture-safe（外部 pinned seq_lens_cpu）、(b) kt MoE 层在 target_verify 图内"hole+host"策略、(c) 验证 accept。**当前判级：本机 DSPARK 不可用，回滚生产 kge85+conc8+chunk16。**
- 产物：run_dspark.sh/restart_dspark.sh（.34，已留档）；boot_dspark_20261228_18*,*5*_34.log ×3；kt_mask 恢复 kge85（md5 35455b24）。

---

## [2026-12-28 20:5x UTC] DSPARK 再探：real-text/预热/glue-fix 三连 OOM 自撞 → 收敛定性本机不可用（载荷竞态）
- 动机：修正 #0.7tps 受随机token+serving编译污染的可能 → real-text bench + 预热 + metadata_glue 跳过 dspark draft-block 捕获（部署端已精确回滚）。
- **载荷自撞 OOM（决定性新增证据）**：kge64 DSPARK boot #4/#5/#6 三连败，同签名 —— GPU 上同刻两 CUDA context ≈ 43.6GB（已完成 target+draft 全量加载）+ 35.2GB（目标模型 MHC prewarm 途中的 partial 加载）→ 78.8/79.18GB 顶穿，崩溃点 deepseek_v4.py:5210 `_prewarm_mhc_kernels → mhc_pre torch.empty(20MB)`。唯一幸存 boot #3（1-in-4）。→ 判定：.34 DSPARK 加载路径存在并发双加载竞态（engram host table 96GB×2 prewarm 加剧），非简单"重试即过"。
- boot 产物：boot_dspark_20261228_{195733,200833,201916}_34.log（OOM 实证）。
- **收敛定性**：DSPARK on .34 不可用：(a) 加载 3/4 OOM 自撞；(b) 幸存 boot verify CUDA-graph × kt host-node 冲突 → 全 eager；(c) target_verify graph capture 782s → boot 25min。60+ 单流 = 架构墙。
- 下一步（若续）：根因应优先查 scheduler 启动 worker/设备映射（双加载竞态），先于 verify 图 × kt 桥接；或换硬件。

---

## [2026-12-28 23:4x UTC] DSPARK 引擎级收尾（clean-boot 实证）：verify 图已正常 replay + 接受率 50%，但 kt CPU 路径使 block 经济仍亏损 → 60+ 在 .34 sglang 域彻底闭合
- **先澄清载荷 OOM**：boot #7（完全 drain 后启动）干净通过原崩溃点 → 先前 #4/#5/#6 三次 OOM = 重启卫生问题（上一进程残留 70GB 未释放，sampler 实证 pid 2017753 为 dying 残留），非引擎缺陷。DSPARK 干净启动可靠。
- **关键实证（boot_dspark_20261228_231333_34.log，health 200，0 glue errors，cuda graph: True）**：
  - verify CUDA graph **正常 replay**（非 eager fallback）——上一轮"metadata glue 失败→全 eager"在本 boot 未发生（可能此前被我删除补丁+干净图捕获）。
  - **accept len 2.3-6.0 / accept rate 0.27-1.00** —— 接受率良好（~50%）。
  - 但 **Decode batch gen throughput 仅 4-17 tps（峰值 46.6 @ accept 6.0/rate 1.00）**；real-text benas 持续 ~5-8 tps。
  - **DSPARK 模式 prefill 崩到 3-8 tok/s**（非 DSPARK chunk16 为 280-580）——prefill 也坏。
  - 根因：verify 6-token 全网前向 × 40 层 kt host-node + draft + accept ≈ 130-200ms/step ≈ 5× 普通 decode step（38ms）；kt CPU 专家路径对 block 不摊销（per-layer host + CPU 与 token 数近线性）→ **block 因子(5-6) ≈ step 成本因子(~5)，DSPARK 净收益 ≈ 1×，实际 ~0.3×（含间隙）**。
- **结论（引擎级、可证伪）**：DSPARK+kt on .34 单流上限 = 普通 decode（~26 tps）附近，实测 5-8 tps（prefill 更坏）。**60+ 在 sglang 侧无解** —— sglang 能给的（graph replay、接受率）都给了，墙在 ktransformers CPU/主机路径。
- **剩余唯一引擎杠杆**：ktransformers C++ host-node/cpu 路径（per-layer ~0.75ms 固定握手：cudaLaunchHostFunc×2 + D2H×4 + worker wake + H2D + merge），削减 → 对普通 decode（26 tps）与 DSPARK 同时生效。已在 sglang-zw main；sglang 侧无连续 decode 步实现（num_continuous_decode_steps 仅 arg 无实现）。

## 2026-12-29：单并发固定开销墙定位（ctx 无关实证）+ direct-callback 试刀纪录（qc/.34）

**结论 1 —— decode ITL 与上下文无关（attention 非瓶颈）**
- ctx-sweep（out=96 warm，kge85/conc8/chunk16/cpuinfer96）：plen 256=33.0ms / 4K=35.1 / 32K=33.7 / 100K=33.5ms ITL。
- 每层 ~0.83ms（33.3/40），100% 为固定 per-layer 机制开销：host-node 触发 + D2H + LLAMAFILE CPU forward（~0.25ms，带宽受限）+ 固定小 kernel + CUDA graph 层间序列化。
- 含义：DSPARK verify/长上下文 ATT 都不救 decode；唯一结构杠杆在「减少每层 host-node 往返」。

**结论 2 —— 纯 CPU-forward 带宽下界**
- top6×40层⇒~2.8GB/step 权重读取，纯 forward 0.25ms/层（内存带宽受限）；调度+同步+拷贝把单层推到 0.6-1.0ms。B=6 块验证线性到 ~4.2ms/层 → speculative 不摊销，判死。

**direct-callback 试刀（→ ktransformers_zw branch wz/research-cuda-direct-callback commit 0ef7fbb）**
- 镜像 Ascend: C++ launch_cuda_graph_forward（单 host-node 内联 forward，去 TaskQueue/去 sync host-node），python 侧 KT_DIRECT_CUDA_FORWARD=1 门控 + capture 检测。
- 微基准（图内单层隔离）：direct 0.96 vs old 1.04ms（~8%）。微 harness 的 torch.cuda.graph 不触发 host-node（outp=0），离线下正确性未闭环。
- 生产启用 00:32 segfault（Multi-thread loading shards 17%，exit -11），研判为 .so 重建与 12-25 产线二进制的构建标记不一致；已回滚并恢复生产（boot_…_004256，health 200，基线不变）。未在产线开启。

**下一步（需人/资源决策）**
(a) 对齐 .so 构建（复现 12-25 二进制基线）后在产线跑 direct-callback A/B —— 若 host-node fire 为主成分，理论单并发 ~50-62tps；
(b) GPU 侧 graph 节点融合 / 多流 device-poll（wk 域工程，彻底去 host-node）。

## 2026-12-29 02:3x UTC：decode 真墙定位 = TP AllReduce（fusion 被硬件禁掉）；60+ 主路径 = TP1+流行度 mask（qc/.34）
- **推翻 12-27 的 host-node 结论**：nsys decode trace 实测 296ms 窗口内 336 次 raw `ncclDevKernel_AllReduce_Sum_bf16_RING_LL` = 271ms（91.7%），37-42 次/step（≈40层×1），p90=771µs / max 63.7ms STALL，AllReduce 间隙 p50=0（全串行）。**decode 墙 = 每层 TP AllReduce over PCIe（无 NVLink）。**
- **fusion 未生效根因（决定性，boot log 1271 行）**：sglang 对 DeepseekV4 自动选 FlashInfer AllReduce Fusion（backend=auto→trtllm），但 preflight 调 `cuMulticastGetGranularity` 在 **H100-PCIe（无 NVLink）** 上 CUDA_ERROR_NOT_SUPPORTED(801) → `Skipping allreduce fusion` → 走 raw ring-LL。另有 `multimem all-gather disabled (no multicast for world_size=2)`。→ 本机 fusion 被硬件拓扑禁用，非版本 bug。
- **customAR 崩溃机理澄清**：去掉 --disable-custom-all-reduce 的崩溃 = sglang custom-all-reduce × CUDA graph capture 冲突（illegal mem 浮出 fp8 MoE quant），与 fusion skip 无关。勿重开该 flag。
- **内存/模型账**：gguf 305GB，专家 ~288GB MXFP4（18.8MB/专家·层），dense ~17.6GB；GPU 专家 FP4→FP8（17.7MB/专家·层）；kt_mask.pt=85/层；TP2 每 rank 复制同一 85/层 ⇒ kge96 OOM 获完整解释。
- **主路径（待执行）**：TP1 单卡（GPU2,kge48,ctx131k）消除全部 AllReduce + **路由流行度 mask**（kt_ep_wrapper 记录器已武装，route_enable 开关，dump /tmp/kt_routing_counts.pt）降 CPU 专家命中。脚本 run_server_34_tp1d.sh 已备。
- **备选代码路径（fork patch 候选）**：flashinfer 0.7.2 提供 `PcieIpcAllReduceWorkspace` / `AllReduceStrategyType`（NCCL/ONESHOT/TWOSHOT…），可在 `flashinfer_comm_fusion.py` 的 NVLink preflight 失败时回退 PCIe/IPC workspace，让非 NVLink 机也能启用融合 allreduce（保 kge85、多卡）。
- **[12-29 02:26 补] TP1 就绪收尾**：掩码物化 /home/ft/kt34/kt_mask_k{48,56}{c,r}.pt（contig/spread，40×384，ltog/gtol 一致，KGE arg 须等列数）；runner run_server_34_tp1d.sh/restart_tp1d.sh（GPU2,kge48,ctx131k,mem0.85, 内存账≈62GB ✔）双份（.34 kt34 + 本地 test/）。迁移后一键 `bash /home/ft/kt34/restart_tp1d.sh` 即可测「去 AllReduce 后的 CPU 地板」；route 数据到位后换流行度掩码二轮。fusion PcieIpc 回退留给迁移后 A/B。
- **[12-29 02:31 定量预测]** nsys deviceId 分解：AllReduce 263ms 中 rank1 独扛 99%（dev1 89.8% rank 时间、dev0 2.8%）→ TP 异步：rank0 快、rank1 PCIe 干等。TP1 单卡纯 GPU compute≈8.3ms/step（两 rank 非通信计算合计 58.4ms/7steps）；TP1 预期 step 12-20ms（含 kge48 CPU 暴露 8-12ms）→ **50-80 tps 压线，流行度掩码必选**（CPU 暴露→3-5ms 后 >60 稳）。
