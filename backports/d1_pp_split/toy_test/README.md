# D1 toy-pp2 真机验证（.31, 2026-12-26, 无 .34 依赖）

## 目的与结论
用微型 dsv41 随机权重模型在 .31 空闲 L40S GPU1/2 上跑 pp_size=2 真机 boot，
验证 D1 pre-mix 补丁最怕的第一道门 —— 不需要 78GB 的 .34 H100、零干扰现役。

## 结果（正信号, 已达成验证目标）
1. **pre-mix assert 门禁通过**：patched deepseek_v4.py + `SGLANG_WZ_D1_PP2=1` + `--pp-size 2`
   ⇒ `_forward_layers_hc_pre_from_prev` 的 `assert pp==1` **未触发**（env 门控生效）。
   反向对照：无 env 时该 assert 会崩（patch 语义正确）。
2. **PP0/PP1 双 rank 均初始化**：make_pp_layers 分段、Distributed 初始化、vision guard
   跳过（无 vision_config → vision_n_layers=0）全部通过。tokenizer 用现成 dsv41 HF。
3. 未能跑通完整生成：.31 的 sglang 是**较新版**（arg_groups 框架），KV 池 sizing 对微型
   shape 抛 ZeroDivisionError(calculate_pool_sizes)——与 D1 无关的通用玩具配置问题。
   .34 v0.5.23 无 arg_groups hook。要完整生成仍以 .34 窗口 E3 为准。

## .31 版本注意事项（gotcha）
- .31 site-packages 的 `arg_groups/deepseek_v4_hook.py:347` 有 **"pipeline parallelism" 硬校验**
  （pp_size>1 raise）。.34 v0.5.23 / fork **没有**此 hook。
- 本次临时给该 hook 加 env 门控(SGLANG_WZ_D1_PP2)绕过测试，**已回滚**还原 .31。

## 复现（如需继续 toy 完整生成）
- config.json 抄 /tmp/d1toy/config.json
- 部署补丁: PYTHONPATH=/tmp/d1patch(仅 sglang/srt/models/deepseek_v4.py)
- hook 门控: sed 改 deepseek_v4_hook.py:347(需再临时打, 用后回滚)
- 启动: SGLANG_WZ_D1_PP2=1 --tp-size 1 --pp-size 2 --load-format dummy
  --tokenizer-path <任一 dsv4 HF> --no-enable-decoder-swa-bounded-replay
- 待解: KV 池 ZeroDivision(bytes_per_full_token=0) —— 属 .31 新版 pool_configurator 玩具 shape 问题
