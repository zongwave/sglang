#!/bin/bash
# .34 维护窗就绪检查: GO only if GPU3 idle + pending 0 + wy34 not working
H=ft@10.9.11.34
B=/home/ft/kt34/boot_baseline2_20261225_162517.log
g3=$(ssh -o BatchMode=yes -o ConnectTimeout=8 $H "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i 3" 2>/dev/null | tr -d ' ')
g2=$(ssh -o BatchMode=yes -o ConnectTimeout=8 $H "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i 2" 2>/dev/null | tr -d ' ')
pend=$(ssh -o BatchMode=yes -o ConnectTimeout=8 $H "tail -400 $B" 2>/dev/null | grep -oE "#queue-req: [0-9]+" | tail -1 | grep -oE "[0-9]+")
wy=$(ps aux | grep wy34_task_watch | grep -v grep | wc -l)
lastact=$(grep "$(date +%H:%M)" /home/ft/wzong/workspace/test/wy34_task.log 2>/dev/null | tail -1 | grep -oE "act=\w+" | tail -1)
echo "GPU2=${g2:-?}% GPU3=${g3:-?}% pending=${pend:-?} wy34_watch=$wy wy34_act=${lastact:-?}"
if [ "${g3:-100}" -eq 0 ] 2>/dev/null && [ "${pend:-1}" -le 0 ] 2>/dev/null; then
  echo ">>> GO: window likely open (confirm wy34 act!=working for >=2min)"
else
  echo ">>> NOGO: GPU3 busy or pending>0 — .34 occupied, do not touch"
fi
