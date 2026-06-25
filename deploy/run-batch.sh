#!/usr/bin/env bash
# Compile ONE batch of the aios-wiki, then stop so you can inspect the vault
# before committing more compute/cost. Walks the corpus incrementally: each run
# processes the next BATCH unprocessed sources (sha ledger skips the rest) and
# writes their pages. Repeat until "remaining: 0".
#
#   bash run-batch.sh [BATCH_SIZE]          # default 2000
#
# Generation backend is whatever the env selects (local qwen by default):
#   export WIKI_GEN_PROVIDER=cloud
#   export WIKI_CLOUD_BASE_URL=https://api.z.ai/api/paas/v4   # GLM-5.2
#   export WIKI_CLOUD_MODEL=glm-5.2
#   export WIKI_CLOUD_API_KEY=...
# Embeddings always stay local (nomic via Ollama).
set -uo pipefail

BATCH="${1:-${WIKI_BATCH_SIZE:-2000}}"
VAULT="${WIKI_VAULT:-/mnt/data/vaults/aios-wiki}"
ENGINE=/mnt/projects/obsidian/wiki-engine
UV=/home/leif/.local/bin/uv
LOCK="$VAULT/.index/compile.lock"
LOGDIR="$VAULT/.logs"
mkdir -p "$VAULT/.index" "$LOGDIR"
LOG="$LOGDIR/batch-$(date +%Y%m%d-%H%M%S).log"

# One run at a time (shares the lock with the full-compile cron).
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "$(date -Is) compile already running — skipping" >>"$LOGDIR/skipped.log"
  exit 0
fi

export WIKI_VAULT="$VAULT"
export WIKI_INDEX_DB="$VAULT/.index/vectors.db"
export OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
cd "$ENGINE"

ledgered_before=$("$UV" run python - <<'PY'
import os, sqlite3
db = os.environ["WIKI_INDEX_DB"]
try:
    print(sqlite3.connect(db).execute("SELECT COUNT(*) FROM sources").fetchone()[0])
except Exception:
    print(0)
PY
)
total=$(find -L "$VAULT/raw" -name '*.md' | wc -l)

{
  echo "=== batch START $(date -Is) on $(hostname) ==="
  echo "batch size: $BATCH   provider: ${WIKI_GEN_PROVIDER:-ollama}   model: ${WIKI_CLOUD_MODEL:-${WIKI_GEN_MODEL:-qwen3:8b}}"
  echo "ledgered before: $ledgered_before / $total"

  "$UV" run python -m wiki_engine.compile --limit "$BATCH" && \
    echo "=== LINT $(date -Is) ===" && \
    "$UV" run python -m wiki_engine.lint
  rc=$?
  echo "=== DONE $(date -Is) (pipeline exit $rc) ==="
} >>"$LOG" 2>&1

ledgered_after=$("$UV" run python - <<'PY'
import os, sqlite3
db = os.environ["WIKI_INDEX_DB"]
try:
    print(sqlite3.connect(db).execute("SELECT COUNT(*) FROM sources").fetchone()[0])
except Exception:
    print(0)
PY
)
remaining=$(( total - ledgered_after ))
echo "batch complete: ledgered $ledgered_before -> $ledgered_after / $total  (remaining: $remaining)" | tee -a "$LOG"
echo "$LOG"
