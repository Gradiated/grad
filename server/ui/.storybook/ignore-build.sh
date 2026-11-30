#!/usr/bin/env bash
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
baseline="${VERCEL_GIT_PREVIOUS_SHA:-}"
# New branches and shallow clones without the last deployment must build.
if [[ -z "$baseline" ]] || ! git cat-file -e "${baseline}^{commit}" 2>/dev/null; then
  exit 1
fi

git diff --quiet "$baseline" HEAD -- \
  server/ui \
  sdks/typescript/src \
  ':!**/*.md'
