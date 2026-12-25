# Deploy freq-mask backport to .34 (H100 GPU#2/#3, dsv41-1214) — turnkey

Status: READY, not yet executed (needs .34 restart authorization; .34 is live-serving traffic).

## Verified base identity (2026-12-25)
.34 site-packages = /home/ft/miniconda3/envs/kt-fn/lib/python3.12/site-packages (python 3.12)
- `sglang/srt/layers/moe/kt_ep_wrapper.py`          : 519 lines — byte-identical to .31 pre-mask base
- `sglang/srt/layers/moe/fused_moe_triton/layer.py` : 2019 lines (Oct 31) — byte-identical to .31 base
=> The exact deployed files in this dir apply cleanly, no rebase needed.

## Deploy steps (run on .30, after authorization + watchdog pause)
kt-fn on .34 = /home/ft/miniconda3/envs/kt-fn (python 3.12)
1. Backup + copy patched files:
   ssh ft@10.9.11.34 'SP=/home/ft/miniconda3/envs/kt-fn/lib/python3.12/site-packages/sglang/srt/layers/moe
   and mv $SP/kt_ep_wrapper.py $SP/kt_ep_wrapper.py.bak_$(date +%Y%m%d_%H%M%S)
       mv $SP/fused_moe_triton/layer.py $SP/fused_moe_triton/layer.py.bak_$(date +%Y%m%d_%H%M%S)'
   scp kt_ep_wrapper.py  ft@10.9.11.34:$SP/kt_ep_wrapper.py
   scp fused_moe_triton_layer.py ft@10.9.11.34:$SP/fused_moe_triton/layer.py
2. (mask collection only) copy topk.py probe + KT_ROUTE_DUMP=1:
   scp topk.py ft@10.9.11.34:$SP/../topk.py   # NOTE: probe file path differs by env — apply as .31 did
3. Restart .34 with same args + env (CUDA_VISIBLE_DEVICES=2,3; kge64; mem0.85; ctx524288;
   api-key sk-ktdsv41-34local; port 8086). Add KT_MASK_PATH only after a kge64 mask is built.
4. Sanity: /v1/models OK -> small completions -> compare decode tps to pre-mask baseline.

## kge64 mask pipeline (needs ~1-2 min of real/bench traffic on .34 with KT_ROUTE_DUMP=1)
- routing dump -> /tmp/kt_routing_counts.pt (keys: logs=[[layer, [expert_ids...]], ...])
- python3 analyze_routing.py /tmp/kt_routing_counts.pt       # coverage curves (expect kge64~83%)
- python3 gen_mask.py 64 /tmp/kt_routing_counts.pt /tmp/kt_mask_k64.pt
- set KT_MASK_PATH=/tmp/kt_mask_k64.pt before .34 restart, verify all-false floor via microbench.

## Watchdog
.30 backend_ops/monitors/kt31_health_watch.sh covers .31 only. Create kt34 equivalent before
touching .34 (or kill -STOP it too) to avoid auto-restart racing the 12-min load.

## UPDATE (2026-12-25): env is filtered for scheduler subprocs — use files
sglang spawn strips shell env for scheduler/detokenizer children (observed:
KT_ROUTE_DUMP / SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE reach the launcher but
NOT the scheduler). The topk.py env-gated probe never fires in kt deploys
and KT_MASK_PATH cannot reach the wrapper via env.

=> kt_ep_wrapper.py now (commit b6eaef4):
- mask: env KT_MASK_PATH -> fallback fixed path /home/ft/kt34/kt_mask.pt (/data/kt_mask.pt)
- routing capture: write /tmp/kt_routing_counts.pt when flag file
  /home/ft/kt34/route_enable exists (no env); hooked in apply (tp_rank 0).

Workflow (one restart):
1. touch /home/ft/kt34/route_enable ; restart
2. let real traffic flow (>=2-3 min); produces /tmp/kt_routing_counts.pt
3. rm /home/ft/kt34/route_enable ; python3 gen_mask.py 64 /tmp/kt_routing_counts.pt /home/ft/kt34/kt_mask.pt
4. restart again (mask auto-picked from fixed path, no env needed)
