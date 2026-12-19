#!/usr/bin/env bash
# Back up the production Postgres database to S3 (Step 13). Run ON the EC2 instance:
#   bash deploy/backup_db.sh
#
# No AWS keys anywhere: the `aws` CLI on EC2 gets short-lived credentials from the instance's
# IAM ROLE (through the metadata service). That role may only write/read under pg/ in the
# backups bucket (deploy/ec2-s3-backup-policy.json).
set -euo pipefail  # stop at the first error, also inside a pipe (pg_dump failing in `a | b`)

cd "$(dirname "$0")/.."  # project root, where .env and docker-compose.prod.yml are

# Read single values from .env without `source`-ing it (sourcing would RUN the file as shell).
env_get() { grep -E "^$1=" .env | tail -n 1 | cut -d= -f2-; }
PGUSER=$(env_get POSTGRES_USER)
PGDB=$(env_get POSTGRES_DB)
BUCKET=${BACKUP_BUCKET:-$(env_get BACKUP_BUCKET)}  # shell value wins (handy for tests)
: "${BUCKET:?Set BACKUP_BUCKET in .env}"

STAMP=$(date -u +%Y%m%dT%H%M%SZ)  # UTC time sorts correctly as text
KEY="pg/${PGDB}-${STAMP}.sql.gz"
TMP=$(mktemp)
trap 'rm -f "$TMP"' EXIT  # delete the local copy whatever happens

# pg_dump runs INSIDE the postgres container (exec -T = no terminal, so the output can be
# piped). Plain SQL (--no-owner --no-privileges) restores into any database/user.
# We write to a temp file first instead of streaming straight to S3: if pg_dump fails halfway,
# nothing half-written is uploaded as if it were a good backup.
docker compose -f docker-compose.prod.yml exec -T postgres \
  pg_dump -U "$PGUSER" -d "$PGDB" --no-owner --no-privileges | gzip > "$TMP"

if [ ! -s "$TMP" ]; then
  echo "Backup file is empty, not uploading." >&2
  exit 1
fi

aws s3 cp "$TMP" "s3://${BUCKET}/${KEY}" --only-show-errors
echo "Backup uploaded: s3://${BUCKET}/${KEY} ($(du -h "$TMP" | cut -f1))"
