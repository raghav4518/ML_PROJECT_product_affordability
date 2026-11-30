#!/usr/bin/env bash
set -euo pipefail

REPOSITORY_URL="https://github.com/raghav4518/ML_PROJECT_product_affordability.git"
BRANCH="main"

if ! command -v git >/dev/null 2>&1; then
  echo "Git is required. Install Git and run this script again." >&2
  exit 1
fi

if [[ -z "$(git config user.name || true)" || -z "$(git config user.email || true)" ]]; then
  echo "Configure your Git commit identity first:" >&2
  echo '  git config --global user.name "Your Name"' >&2
  echo '  git config --global user.email "you@example.com"' >&2
  exit 1
fi

if [[ ! -d .git ]]; then
  git init --initial-branch="$BRANCH"
else
  git branch -M "$BRANCH"
fi

if git remote get-url origin >/dev/null 2>&1; then
  CURRENT_REMOTE="$(git remote get-url origin)"
  if [[ "$CURRENT_REMOTE" != "$REPOSITORY_URL" ]]; then
    echo "The origin remote is already set to: $CURRENT_REMOTE" >&2
    echo "Expected: $REPOSITORY_URL" >&2
    echo "Update the remote deliberately, then rerun this script." >&2
    exit 1
  fi
else
  git remote add origin "$REPOSITORY_URL"
fi

git add -A
if ! git diff --cached --quiet; then
  git commit -m "Build product affordability prediction project"
else
  echo "No new staged changes to commit."
fi

git push --set-upstream origin "$BRANCH"
