# 维护窗启停协议（wy34 释放 .34 即刻执行）— 2026-12-26

> .34 = H100-PCIe×2(GPU#2/#3) aarch64 / kt sglang v0.5.23+0.7.3 / DeepSeek-V4.1-Flash-1214 (TP2 PP1)
> 现役基线：masked legacy, 单流 decode 服务器口径 22-25 tps（耗时 ~31-33ms/step, 87 AllReduce/step × ~0.35ms）
> 目标 40+ tps。D2 线已由 .31 传输 AB 实测关闭（见 backports/d2_p2p_proto/AB_RESULT.md）。

## 0. 触发条件（满足才动 .34）
- GPU3 util=0 持续 ≥2min 且 log 无新 Prefill/Decode 行、pending=0
- wy34 task 状态非 working（检查 tmux / wy34_task.log）
- 现役服务可随时重启回滚

## 1. 先落基线（必须，同模型同上下文同并发）
```
cd /home/ft/kt34 && cp run_server_34.sh run_server_34_orig.bak
bash run_server_34.sh    # 原样 -> 等待 ready (12min)
python3 bench34_remote_fast.py  # 3 轮, 读 gen-throughput 行 → 更新基线
```

## 2. 实验序列（每项 = 改启动项 → 重启 → 3 轮 bench → 回滚，全程 log 留档）
| # | 实验 | 启动改动 | 预期 | 风险 | 裁决 gate |
|---|------|----------|------|------|-----------|
| E1 | ~~num_continuous_decode_steps=2~~ **已死路** | 声明但 v0.5.23 运行逻辑零消费(已核 .34 实装+fork) | 无 | 无 | 移除, 不花窗口 |
| E2 | chunked_prefill 8192→4096 | `--chunked-prefill-size 4096` | 冷 prefill TTFT 87s→~30-50s | 低-中 | 长 ctx 并发 prefill 优先 |
| E2b | prefill-decode 交错 | `--prefill-decode-interval N`(已实装 scheduler.py:1353) | 并发下 TTFT/prefill 饥饿缓解 | 低 | 并发压测(非单流 decode 墙) |
| E3 | D1: pp_size=2 首探 | `--tp 1 --pp 2 --language-model-only True` + D1 pre-mix 补丁 | 87→~1 交接/步, 理论 60-120 | 高(预-mix 交接全新, 需 golden) | 能 boot + golden 一致才推进 |
| E5 | **DSpark/NextN 投机解码**（最高 EV 候选, 已核可纯配置启用） | `--speculative-algorithm dspark --speculative-num-steps 4 --speculative-dspark-block-size 5`(sps/confidence 文件可选, 无则回退默认) | 每 accepted draft token 省一次 87-allreduce 全步 → 每 token 平均 AR 数≈87/accept, 实测 decode 22-25→~35-55 | 中(kt+dspark 兼容性/accept 率未知) | 启动成功 + 生成正确 + tps 提升 |
| E4 | decode graph eager 对照 | `--cuda-graph-max-bs-decode 0` | 量化图 replay 开销 | 低 | 记录, 不期望更快 |

## 3. D1 最小补丁规格（E3 前置, 勿盲改现役）

**已落地(env 门控, 默认 off): `deepseek_v4.py` pre-mix PP 交接补丁**（`SGLANG_WZ_D1_PP2=1`）
- **部署路径(已核): ** .34 live env = `/home/ft/miniconda3/envs/kt-fn`(ps 实证),
  两处 site-packages deepseek_v4.py md5 均 = 66ae2021 = 补丁前版(与 fork C1 同步一致)
  → `deploy_d1_patch.sh apply`(备份+双副本 scp+验证) 单文件 drop-in; revert 一键回滚
  - 前置确认: fork 补丁后 md5=689a57cb; D1 补丁仅动 deepseek_v4.py(单文件)
- :3988 assert 条件化(pp>1 需 env); rank0 尾段 PPProxyTensors 增带 `last_pre`;
  rank1 起头用 `last_pre` seed `HcState.pre`（延续 pre 链）. 默认 pp1=零行为变化.
- **vision+PP guard(:4712) 绕过 = 纯配置 `--language-model-only True`**（.34 模型
  vision_n_layers=32 已复算; 文本-only 场景安全, 顺带释放 ViT 显存）— 免第二处改码.
- 下一步 .34 窗口: 造 SGLANG_WZ_D1_PP2=1 + `--tp 1 --pp 2 --language-model-only True`
  boot, 先 golden logprob 对拍(TP2 基线) 再谈性能.
- 位置1 `python/sglang/srt/models/deepseek_v4.py:3988`：`assert pp_group.world_size==1` 需条件化。
  `.34 模型 = DeepseekV41Config, hc_pre_from_prev_sublayer=True 硬编码(srt/configs/deepseek_v41.py:47)`
  ⇒ pre-mix 路径必然触发；pp_size=2 时首段(rank0)此函数产出的 `HcState/residual/tail` 状态需经
  `PPProxyTensors` 跨 rank 交接，不能只交 hidden_states（现非 pre-mix 分支已有 flatten(1) 桥, pre-mix 分支没有）。
- 实现策略：env `SGLANG_WZ_D1_PP2=1` 门控（默认 off, pp=1 行为零变化）。
  先补「交接 HcState(+residual) 到 PPProxyTensors」，golden 对拍（vs TP2 基线 logprob, 数 prompt）
  通过后再放开 prefetch。**每一步验证 gold 一致后才前进，禁止跳过。**
- 交接载荷（现役 config）：hidden_states 3D mHC(hc_mult=4) + residual + KV/index source layer 20 归属。
  kv_source_layer_ids 含 20 ⇒ 尾段 rank 本地产 layer20 KV；index_source 20 在边界；engram[1,14] 全首段、
  dspark[37-39]+nextn3 全尾段(负载不均, 首段 20 层 vs 尾段 20+nextn, 先用 20/20 验证正确性不管平衡)。

## 4. 回滚
- 任何实验失败/超时/OOM：`cp run_server_34_orig.bak run_server_34.sh && bash run_server_34.sh` 回现役基线
- 禁止 kill -9 裸 pid（用 comm 匹配）；杀后等 GPU 残留 reap 20-45s

## 4. golden gate 工具（E0/E3 数值一致门槛, 已备）
- `backports/acc_probe/snap_serials.py --base http://10.9.11.34:8086 --tag <cfg>` : 同一组固定 prompt
  (短/中/代码/数学, temp=0, max_tokens=32) 采集生成+每位置 top-k logprob → snap_<tag>.json
- `backports/acc_probe/cmp_serials.py snap_a snap_b` : 逐 token 一致率 + top-k Jaccard + max logprob 差,
  VERDICT PASS/FAIL(exit code)。已在假数据验证 PASS/FAIL 两路。
- 流程: E0 打 TP2 基线快照 → E3 boot pp2 → 打 pp2 快照 → cmp 需 PASS(100% token 一致) 才谈性能;
  FAIL 即回滚 TP2, 检查 pre-mix 交接(seed/return 逻辑或 shape 不匹配硬报错).

## 5. 落账
- 每项实验：commit fork（如改码）+ Redmine #344 journal（改动/命令/log 路径/3 轮数字/裁决）
- 最终对比表：baseline vs E1-E4（同模型同 ctx 同并发 3 轮 p50/p95）
