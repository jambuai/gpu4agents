#!/usr/bin/env bash
# Keeps `gpu gateway` (the local Anthropic<->OpenAI adapter Claude Code talks
# to on 127.0.0.1:18090) alive. `gpu gateway install` only writes a systemd
# user unit - this chroot has no running systemd (PID 1 is Android's own
# init), so that unit is never actually started or restarted by anything.
# This loop is the same pattern already used for server.py: check, restart,
# repeat, forever, from the Magisk boot script.
set -u
cd /root/engagements/redmi-lab || exit 1
LOG=/root/engagements/redmi-lab/.jambugpu/gateway-watchdog.log
mkdir -p "$(dirname "$LOG")"

is_up() {
  (ss -tln 2>/dev/null || netstat -tln 2>/dev/null) | grep -q '127\.0\.0\.1:18090'
}

echo "$(date) watchdog started" >> "$LOG"
while true; do
  if ! is_up; then
    echo "$(date) gateway down - restarting" >> "$LOG"
    nohup gpu gateway start >> "$LOG" 2>&1 &
    sleep 5
    if is_up; then
      echo "$(date) gateway back up" >> "$LOG"
    else
      echo "$(date) gateway still down after restart attempt" >> "$LOG"
    fi
  fi
  sleep 15
done
