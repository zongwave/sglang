#!/bin/bash
# kt sglang dsv4.1-flash-1214 @ .34 GPU2,3(TP2)  ROUTING-CAPTURE/MASK variant (turnkey)
# Usage: bash run_server_34_routing.sh        (legacy kge64, no mask)
#        KT_MASK_PATH=/tmp/kt_mask_k64.pt bash run_server_34_routing.sh
#        KT_ROUTE_DUMP=1 bash run_server_34_routing.sh   (collect routing for mask build)
set -uo pipefail
GPU="${GPU:-2,3}"; PORT="${PORT:-8086}"
MODEL=/data/models/DeepSeek-V4.1-Flash-1214
KT_WEIGHT=/data/models/dsv41-flash-1214-bf16-mxfp4.gguf
APIKEY=sk-ktdsv41-34local
CTX="${CTX:-524288}"; MEM="${MEM:-0.85}"; KGE="${KGE:-64}"; CONC="${CONC:-2}"
LOG="$HOME/kt34/boot_$(date +%Y%m%d_%H%M%S)_34r.log"
mkdir -p "$HOME/kt34"
OLD=$(ss -ltnp 2>/dev/null | grep ":$PORT " | grep -oP 'pid=\K[0-9]+' | sort -u)
for p in $OLD; do echo "stale pid=$p TERM"; kill "$p" 2>/dev/null; done
[ -n "$OLD" ] && sleep 10
for p in $OLD; do kill -0 "$p" 2>/dev/null && { echo "pid=$p KILL"; kill -9 "$p"; }; done
IFS=',' read -ra GS <<< "$GPU"
for i in $(seq 1 24); do
  used=0
  for g in "${GS[@]}"; do
    u=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits)
    used=$((used+u))
  done
  [ "$used" -lt 2000 ] && break
  echo "wait gpu drain: used=${used}MiB ($i/24)"; sleep 5
done
source ~/miniconda3/etc/profile.d/conda.sh && conda activate kt-fn
export CUDA_VISIBLE_DEVICES="$GPU"
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export SGLANG_WARMUP_TIMEOUT=3600 SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=0 SGLANG_FP8_PAGED_MQA_LOGITS_TORCH=0
export SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0
export SGLANG_HACK_FLASHMLA_BACKEND=triton SGLANG_AUTO_NUMA_BIND=0 SGLANG_NUMA_BIND_V2=0
export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1 SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank SGLANG_ENGRAM_HOST_TABLE_INTERLEAVE=1 SGLANG_DSV4_FP4_DEQUANT=1
[ -n "${KT_MASK_PATH:-}" ] && export KT_MASK_PATH
[ -n "${KT_ROUTE_DUMP:-}" ] && export KT_ROUTE_DUMP
echo "[kt34r] GPU=$GPU PORT=$PORT CTX=$CTX MEM=$MEM KGE=$KGE mask=${KT_MASK_PATH:-none} route=${KT_ROUTE_DUMP:-0} log=$LOG"
cd ~/kt34 2>/dev/null || cd ~
exec python -m sglang.launch_server \
  --model-path "$MODEL" --tokenizer-path "$MODEL" --trust-remote-code \
  --kt-method LLAMAFILE --kt-weight-path "$KT_WEIGHT" \
  --kt-cpuinfer "${CPUINFER:-96}" --kt-threadpool-count "${TPT:-8}" --kt-num-gpu-experts "$KGE" \
  --tensor-parallel-size 2 --host 0.0.0.0 --port "$PORT" --api-key "$APIKEY" \
  --served-model-name deepseek-v41-flash \
  --context-length "$CTX" --mem-fraction-static "$MEM" \
  --max-running-requests "$CONC" --chunked-prefill-size 8192 --max-prefill-tokens 16384 \
  --kv-cache-dtype fp8_e4m3 --swa-full-tokens-ratio 0.4 --cuda-graph-max-bs-decode 2 \
  --watchdog-timeout 3600 --disable-custom-all-reduce --disable-shared-experts-fusion \
  --enable-cache-report --skip-server-warmup \
  --reasoning-parser deepseek-v41 --tool-call-parser deepseekv41
