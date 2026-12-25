#!/bin/bash
# Auto-retry kt34 8086 launch up to 3 times. FIXED 2026-12-25:
# old version mis-detected "died" during the GPU-drain wait. New logic:
# success = /v1/models 200; failure = launcher gone AND port free AND >=40s.
L=/home/ft/kt34/relaunch_retry.log
MAX=3
for i in $(seq 1 $MAX); do
  if ss -ltn 2>/dev/null | grep -q ":8086 "; then echo "$(date +%H:%M:%S) already serving" >> $L; exit 0; fi
  echo "$(date +%H:%M:%S) attempt $i/$MAX" >> $L
  cd ~/kt34 && nohup bash /home/ft/kt34/run_server_34.sh >> /home/ft/kt34/boot_r6.log 2>&1 &
  T0=$(date +%s)
  while true; do
    H=$(curl -s -m3 -o /dev/null -w "%{http_code}" http://127.0.0.1:8086/v1/models -H "Authorization: Bearer sk-ktdsv41-34local" 2>/dev/null)
    if [ "$H" = "200" ]; then echo "$(date +%H:%M:%S) UP (v1 200) after $(( $(date +%s) - T0 ))s" >> $L; exit 0; fi
    NOW=$(date +%s); EL=$(( NOW - T0 ))
    if [ "$EL" -ge 40 ] && ! pgrep -f "sglang.launch_server" >/dev/null && ! ss -ltn 2>/dev/null | grep -q ":8086 "; then
      echo "$(date +%H:%M:%S) died at ${EL}s, retry" >> $L; break
    fi
    [ "$EL" -ge 1500 ] && { echo "$(date +%H:%M:%S) timeout 25min" >> $L; break; }
    sleep 15
  done
done
echo "$(date +%H:%M:%S) FAILED all $MAX" >> $L
