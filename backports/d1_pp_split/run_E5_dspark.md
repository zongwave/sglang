# E5: DSpark 投机解码启动模板 & 成功判据（维护窗即用）

## 一、启动（在 .34; run_server_34.sh 基础上加 4 个 flag）
对 run_server_34.sh 的 python launch 行追加：
```
  --speculative-algorithm dspark \
  --speculative-num-steps 4 \
  --speculative-dspark-block-size 5 \
  --speculative-use-rejection-sampling   # 可选: 开启 rejection sampling(默认 False 为 greedy accept)
```
> 无需 sps_table/confidence 文件（dspark_planner:180 仅日志标签 or "uninitialized"）。
> 不动 kt arg / TP2 / decode cuda graph（最大 BS 先保持 2；若 capture 冲突则 --cuda-graph-max-bs-decode 0 试两版）。

## 二、成功判据（每项都要有 log/数字）
1. boot：`sglang` 日志出现 DSpark worker 启动/ragged-verify scheduler 行（grep dspark）。
2. 数值正确性：`cmp_serials.py snap_baseline snap_e5` 需 PASS（同一组 prompt 生成一致）。
3. 吞吐：3 轮 bench34_remote_fast.py 的服务器 gen-throughput 中位数 vs E0 基线。
   - 目标: decode 22-25 → 35+（单流 40+ 更佳）。
4. accept 证据（如日志有 draft/accepted 计数则记录；没有则以 tps 增益为准）。

## 三、回滚
去掉上述 4 flag 重启即回 E0；或 run_server_34_orig.bak 恢复。
## 四、风险
- kt(专家 MXFP4) + dspark draft/verify 兼容性未知——boot 或首个请求崩则记 log 立即回滚（E5 判 CANNOT）。
- 若 E5 崩/无增益 → 窗口转 E3(D1 pp2 引擎手术)。
