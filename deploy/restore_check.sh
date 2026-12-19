#!/usr/bin/env bash
# Prove the latest S3 backup can really be restored (Step 13). Run ON the EC2 instance:
#   bash deploy/restore_check.sh
#
# A backup you never restored is only a hope. This downloads the newest backup, loads it into
# a FRESH database (shopdb_restore) next to the live one, compares row counts table by table,
# then drops the copy. The live database is only read, never changed.
# Run it right after backup_db.sh: chats in between make the live counts grow (a real
# difference then is expected, not a failed restore).
set -euo pipefail

cd "$(dirname "$0")/.."

env_get() { grep -E "^$1=" .env | tail -n 1 | cut -d= -f2-; }
PGUSER=$(env_get POSTGRES_USER)
PGDB=$(env_get POSTGRES_DB)
BUCKET=${BACKUP_BUCKET:-$(env_get BACKUP_BUCKET)}  # shell value wins (handy for tests)
: "${BUCKET:?Set BACKUP_BUCKET in .env}"
RESTORE_DB="${PGDB}_restore"

COMPOSE="docker compose -f docker-compose.prod.yml"
psql_in() { $COMPOSE exec -T postgres psql -U "$PGUSER" -d "$1" -v ON_ERROR_STOP=1 -q "${@:2}"; }

# Newest object under pg/ (names contain the UTC time, so text order = time order).
LATEST=$(aws s3 ls "s3://${BUCKET}/pg/" | awk '{print $4}' | sort | tail -n 1)
: "${LATEST:?No backups found in s3://${BUCKET}/pg/}"
echo "Restoring s3://${BUCKET}/pg/${LATEST} into database ${RESTORE_DB} ..."

TMP=$(mktemp)
trap 'rm -f "$TMP"' EXIT
aws s3 cp "s3://${BUCKET}/pg/${LATEST}" "$TMP" --only-show-errors

# Fresh, empty database every time (a leftover from an earlier check would hide errors).
$COMPOSE exec -T postgres dropdb -U "$PGUSER" --if-exists "$RESTORE_DB" 2>/dev/null || true
$COMPOSE exec -T postgres createdb -U "$PGUSER" "$RESTORE_DB"
# > /dev/null hides the restore's normal output (SET, setval rows); errors still show on stderr.
gunzip -c "$TMP" | psql_in "$RESTORE_DB" > /dev/null

# Compare: our tables + LangGraph's checkpoints (the conversations themselves).
TABLES="customers products orders order_items refunds handoff_tickets conversation_metrics checkpoints"
ok=1
printf "%-22s %10s %10s\n" table live restored
for t in $TABLES; do
  live=$(psql_in "$PGDB" -tAc "SELECT count(*) FROM $t")
  restored=$(psql_in "$RESTORE_DB" -tAc "SELECT count(*) FROM $t")
  mark=""
  [ "$live" = "$restored" ] || { mark="  <-- differs"; ok=0; }
  printf "%-22s %10s %10s%s\n" "$t" "$live" "$restored" "$mark"
done

$COMPOSE exec -T postgres dropdb -U "$PGUSER" "$RESTORE_DB"

if [ "$ok" = 1 ]; then
  echo "RESTORE CHECK PASSED: all counts match."
else
  echo "Counts differ (did someone chat after the backup? run backup_db.sh again, then this)." >&2
  exit 1
fi
