#!/usr/bin/env bash
# Build web/site and deploy it to the Cloudflare Pages project `longlive-rs`.
# Needs CLOUDFLARE_API_TOKEN (Pages: Edit) and CLOUDFLARE_ACCOUNT_ID. The
# project is classic Pages (created once with `wrangler pages project create
# longlive-rs --production-branch main --force`; later deploys need no flag)
# and serves https://longlive-rs.pages.dev. The custom domain longlive.gialabs.sh
# is attached to the project but answers only once a proxied CNAME `longlive`
# → longlive-rs.pages.dev exists in the gialabs.sh zone.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CLOUDFLARE_API_TOKEN:?set CLOUDFLARE_API_TOKEN}"
: "${CLOUDFLARE_ACCOUNT_ID:?set CLOUDFLARE_ACCOUNT_ID}"
python3 web/build.py
npx -y wrangler@4 pages deploy web/site --project-name longlive-rs --branch main --commit-dirty=true
