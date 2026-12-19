#!/usr/bin/env bash
# ONLY needed if you run WITHOUT an Elastic IP (Step 13). Run ON the EC2 instance after each start:
#   bash deploy/update_domain.sh
#
# Without an Elastic IP, AWS gives the instance a NEW public IP on every start, so the
# sslip.io name changes too. This reads the current IP from the instance metadata service,
# writes the new API_DOMAIN into .env and recreates Caddy (it then gets a certificate for the
# new name). After this you must ALSO rebuild + re-upload the frontend with the new URL
# (docs/DEPLOY.md, "If you don't use an Elastic IP").
set -euo pipefail
cd "$(dirname "$0")/.."

# IMDSv2: first ask for a short-lived session token (PUT), then use it for the read. This
# token step is what blocks some server-side request forgery tricks against the metadata.
MD=http://169.254.169.254/latest
TOKEN=$(curl -sf -X PUT "$MD/api/token" -H "X-aws-ec2-metadata-token-ttl-seconds: 60")
IP=$(curl -sf -H "X-aws-ec2-metadata-token: $TOKEN" "$MD/meta-data/public-ipv4")
DOMAIN="${IP//./-}.sslip.io"  # 13.233.1.2 -> 13-233-1-2.sslip.io

if grep -q '^API_DOMAIN=' .env; then
  sed -i "s/^API_DOMAIN=.*/API_DOMAIN=${DOMAIN}/" .env
else
  echo "API_DOMAIN=${DOMAIN}" >> .env
fi

# `up -d` notices Caddy's API_DOMAIN changed and recreates only that container.
docker compose -f docker-compose.prod.yml up -d caddy
echo "API URL is now: https://${DOMAIN}"
echo "Next: rebuild the frontend with VITE_API_URL=https://${DOMAIN} and upload dist/ to S3."
