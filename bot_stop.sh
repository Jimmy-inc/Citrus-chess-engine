#!/bin/bash
# Ends bot job $1 at the first gap between games, giving up at $2 (HH:MM).
# Safer than bot_handover.sh: besides the status API ("playing"), which showed
# the bot not playing during a classical game on Nov 10, it asks Lichess for
# the bot's current game and waits until that game's status is no longer
# "started". Both must say idle on two checks 15 s apart.
old=$1 deadline=$2
idle=0
while [ "$(date +%H:%M)" \< "$deadline" ]; do
  squeue -j "$old" -h | grep -q . || { echo "$(date +%T) job $old already gone"; exit 0; }
  status=$(curl -s --max-time 10 "https://lichess.org/api/users/status?ids=Jimmy_inc3710")
  game=$(curl -s --max-time 10 -H "Accept: application/json" \
    "https://lichess.org/api/user/Jimmy_inc3710/current-game?moves=false" | head -c 300)
  if echo "$status" | grep -q "\"online\":true" && ! echo "$status" | grep -q "\"playing\":true" \
     && echo "$game" | grep -q "\"status\":" && ! echo "$game" | grep -q "\"status\":\"started\""; then
    idle=$((idle + 1))
  else
    idle=0
  fi
  if [ $idle -ge 2 ]; then
    echo "$(date +%T) between games ($status ${game:0:120}): cancelling $old"
    scancel "$old"
    exit 0
  fi
  sleep 15
done
echo "$(date +%T) no gap before $deadline; job $old left running"
