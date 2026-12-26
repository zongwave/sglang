#!/bin/bash
# D1 补丁 drop-in 部署/回滚（.34 site-packages 两个副本; live=miniconda kt-fn, ps 已确认）
# 用法: ./deploy_d1_patch.sh apply | revert | verify
# 前置: fork 补丁文件已推; 本机文件 = python/sglang/srt/models/deepseek_v4.py (md5 689a57cb...)
set -e
H=ft@10.9.11.34
PATCH=/home/ft/wzong/workspace/opensource/sglang-zw/python/sglang/srt/models/deepseek_v4.py
DESTS=(
  "/home/ft/miniconda3/envs/kt-fn/lib/python3.12/site-packages/sglang/srt/models/deepseek_v4.py"
  "/home/ft/kt/kt-fn/lib/python3.12/site-packages/sglang/srt/models/deepseek_v4.py"
)
case "$1" in
  verify)
    echo "== md5 (fork patched vs .34 pre-patch baseline 66ae2021...) =="
    echo "patch : $(md5sum "$PATCH" | cut -d' ' -f1)"
    for d in "${DESTS[@]}"; do
      echo "live? : $(ssh -o BatchMode=yes $H "md5sum $d" 2>/dev/null | cut -d' ' -f1)  $d"
    done
    ;;
  apply)
    echo "== backup =="
    ssh -o BatchMode=yes $H 'cp -p '"${DESTS[0]}"' '"${DESTS[0]}"'.wzd1.bak; cp -p '"${DESTS[1]}"' '"${DESTS[1]}"'.wzd1.bak; echo backed-up'
    echo "== scp patch (miniconda live + kt copy) =="
    scp -o BatchMode=yes "$PATCH" $H:"${DESTS[0]}"
    scp -o BatchMode=yes "$PATCH" $H:"${DESTS[1]}"
    echo "== verify =="
    for d in "${DESTS[@]}"; do
      echo "now   : $(ssh -o BatchMode=yes $H "md5sum $d" 2>/dev/null | cut -d' ' -f1)  $d"
    done
    ;;
  revert)
    echo "== restore .wzd1.bak =="
    ssh -o BatchMode=yes $H 'cp -p '"${DESTS[0]}"'.wzd1.bak '"${DESTS[0]}"'; cp -p '"${DESTS[1]}"'.wzd1.bak '"${DESTS[1]}"'; echo restored'
    ;;
  *) echo "usage: $0 apply|revert|verify"; exit 1;;
esac
