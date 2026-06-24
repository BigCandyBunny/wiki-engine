#!/usr/bin/env bash
# Full-corpus compile + lint of the aios-wiki. Safe to run from cron: a flock
# guard prevents overlapping runs, and systemd-inhibit blocks idle/sleep/shutdown
# so a long run finishes even on a laptop that would otherwise suspend.
#
#   bash run-full-compile.sh
#
set -uo pipefail

VAULT=/mnt/data/vaults/aios-wiki
ENGINE=/mnt/projects/obsidian/wiki-engine
UV=/home/leif/.local/bin/uv
LOCK="$VAULT/.index/compile.lock"
LOGDIR="$VAULT/.logs"
mkdir -p "$VAULT/.index" "$LOGDIR"
LOG="$LOGDIR/compile-$(date +%Y%m%d-%H%M%S).log"

# One run at a time. If a compile is already going, exit quietly (cron-friendly).
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "$(date -Is) compile already running — skipping" >>"$LOGDIR/skipped.log"
  exit 0
fi

export WIKI_VAULT="$VAULT"
export WIKI_INDEX_DB="$VAULT/.index/vectors.db"
export OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
cd "$ENGINE"

{
  echo "=== full compile START $(date -Is) on $(hostname) ==="
  echo "sources: $(find -L "$VAULT/raw" -name '*.md' | wc -l)"

  # Best-effort keep-awake: hold an idle/sleep inhibitor in the BACKGROUND so it
  # can never gate the compile. If polkit denies it (headless/detached), we note
  # it and carry on — the compile is what matters.
  systemd-inhibit --what=idle:sleep --who="aios-wiki" \
                  --why="full wiki compile" --mode=block sleep infinity &
  INHIBIT_PID=$!
  sleep 1
  if kill -0 "$INHIBIT_PID" 2>/dev/null; then
    echo "keep-awake: sleep/idle inhibitor held (pid $INHIBIT_PID)"
  else
    echo "keep-awake: inhibitor DENIED by polkit; relying on host being always-on"
  fi

  "$UV" run python -m wiki_engine.compile && \
    echo "=== LINT $(date -Is) ===" && \
    "$UV" run python -m wiki_engine.lint
  rc=$?

  kill "$INHIBIT_PID" 2>/dev/null
  echo "=== DONE $(date -Is) (pipeline exit $rc) ==="
} >>"$LOG" 2>&1

echo "$LOG"
