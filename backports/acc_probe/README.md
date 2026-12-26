# 精度对拍 (kt+gguf vs 原始权重) — 离线/空窗验证脚本集

背景: 无机器可原生部署 dsv4.1-flash-1214，先备好可跑的对拍工具，等 .34/wy 空窗或新机器即用。
静态结论(已落 Redmine #344 + 本 dir 证据):
- kt: 专家 MXFP4(4bit,block32) / attention+dense BF16
- 官方 raw: 专家 FP8(int8+e8m0-sc,block16) / attention+dense FP8
- kt 在非专家路径更精, 专家路径低 2x 位宽 → 端到端需动态对拍定

## 对拍口径
同一组 prompt (短/中/长 + 工具调用形态), 同 seed/temp:
1. logprob 重合率: 每 token 位置 top-k 集合 Jaccard
2. 生成 token 序列一致性 (贪婪)
3. 跨服务: .34:8086(kt) vs 参考(官方 raw 直部署或离线 kernel)

## 工具
- probe_logprob.py: 单请求带 logprob 采集 (openai compat, /v1/completions 或 /v1/responses)
- (待空窗) 对比脚本汇总 jaccard/maxdiff
