# B 补丁 .34(H100) 窗口 runbook — fused-MoE post（40+ 目标，golden gate）

> 前提：wy 释放 .34（GPU3 util=0 ≥2min 连续，wy34 task 非 working）。全程 log+产物留档。

## E0 基线（先跑，必须）
1. 确认现役 = run_server_34.sh（masked legacy）健康（8086 health 200）。
2. golden snap（.34 基线）：
   `cd /home/ft/wzong/workspace/test && python3 <acc_probe>/snap_serials.py --base http://10.9.11.34:8086 --key <api> --tag e0_b34 --out /tmp/golden34`
3. decode collective 计数（保持现役不下线）：
   `echo 20 > /home/ft/kt34/wz_decode_prof.flag` → 打一个 decode 请求 → 读 /tmp/wzdecode/trace_r?_*.json，
   数 `ncclDevKernel_AllReduce` / cudaGraphLaunch = 每步 collective 数（预期 ~87）。
4. decode 吞吐基线：bench34_remote_fast.py 3 轮（读 gen-throughput 行）。

## B 实验（E0 落档后）
1. `./deploy_b_patch.sh apply`（备份 + scp deepseek_v4_mhc.py 05bbfbed + 注入 env 到 run_server_34.sh）→
2. 重启：`ssh .34 'pkill -f launch_server; sleep 12; cd /home/ft/kt34 && bash run_server_34.sh'`（等 ~12min ready）
3. boot log 确认无错误（fused post 路径 hit）：启动后同一个 decode 请求下
   `echo 20 > /home/ft/kt34/wz_decode_prof.flag` → 数 collective（预期 87→~47）。
4. golden snap（同 E0 prompts, tag=b_fused）→ `cmp_serials.py e0_b34 b_fused`：
   **VERDICT 必须 PASS**（token 一致）；FAIL 即 `deploy_b_patch.sh revert` + 重启回基线。
5. decode 吞吐 3 轮（bench34_remote_fast.py）。
6. 若 count 不降或 golden FAIL → 回滚（revert），记入 issue#2/#344，B 关闭。

## 判据汇总（三连全过才算 B 有效）
boot ✓ · golden PASS（cmp_serials 100% token 一致）· collective 87→~47 · decode 提升（.34 服务器口径 ~22-25→目标 40+）

## 已知风险/回滚
- kt MoEOutput 非 FlashInferTrtllmDeferredFinalizeOutput ⇒ fused 不 engage（count 不降/输出错）→ revert
- 高速率请求在窗口内禁止（避免污染计数/bench）
- 所有数字必须带 log/产物路径（boot_*.log, trace json, snap_*.json, bench log）
