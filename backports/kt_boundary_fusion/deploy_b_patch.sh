#!/bin/bash
# B-patch 部署/回滚（.34 H100, deepseek_v4_mhc.py sm90 fused-post bring-up）
# 用法: ./deploy_b_patch.sh apply | revert | verify
# 前置: fork 补丁文件已推; md5 05bbfbed... (env-gated, 默认 off 生产零影响)
set -e
H=ft@10.9.11.34
PATCH=/home/ft/wzong/workspace/opensource/sglang-zw/python/sglang/srt/models/deepseek_v4_mhc.py
DEST=/home/ft/miniconda3/envs/kt-fn/lib/python3.12/site-packages/sglang/srt/models/deepseek_v4_mhc.py
RUN=/home/ft/kt34/run_server_34.sh
case "$1" in
  verify)
    echo "fork : $(md5sum "$PATCH" | cut -d' ' -f1)"
    echo ".34  : $(ssh -o BatchMode=yes $H "md5sum $DEST" 2>/dev/null | cut -d' ' -f1)"
    echo "run  : $(ssh -o BatchMode=yes $H "grep -c SGLANG_WZ_HOPPER_FUSED_POST $RUN" 2>/dev/null) (1=env injected)"
    ;;
  apply)
    echo "== backup =="
    ssh -o BatchMode=yes $H 'cp -p '"$DEST"' '"$DEST"'.bpatch.bak; cp -p '"$RUN"' '"$RUN"'.bpatch.bak; echo backed-up'
    echo "== scp patch =="
    scp -o BatchMode=yes "$PATCH" $H:"$DEST"
    echo "== inject env into run_server_34.sh (backup=run_server_34.sh.bpatch.bak) =="
    ssh -o BatchMode=yes $H "grep -q SGLANG_WZ_HOPPER_FUSED_POST $RUN || sed -i '1i export SGLANG_WZ_HOPPER_FUSED_POST=1' $RUN; echo injected"
    echo "== verify =="
    echo "patch : $(ssh -o BatchMode=yes $H "md5sum $DEST"|cut -d' ' -f1) (want 05bbfbed...)"
    echo "run   : $(ssh -o BatchMode=yes $H "grep SGLANG_WZ_HOPPER_FUSED_POST $RUN")"
    echo "== 下一步（窗口）: ssh .34 bash run_server_34.sh 启动; 按 WINDOW_RUNBOOK.md E0→B 三连 =="
    ;;
  revert)
    echo "== restore =="
    ssh -o BatchMode=yes $H 'cp -p '"$DEST"'.bpatch.bak '"$DEST"'; cp -p '"$RUN"'.bpatch.bak '"$RUN"'; echo restored'
    ;;
  *) echo "usage: $0 apply|revert|verify"; exit 1;;
esac
