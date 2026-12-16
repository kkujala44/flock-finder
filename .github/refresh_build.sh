#!/usr/bin/env bash
# Installs the packages, builds the page and commits it. If any part fails, starts again from a clean copy,
# up to 2 more times. The run only fails (and GitHub only emails) when all 3 tries fail.
[ "$GITHUB_ACTIONS" = "true" ] || { echo "Only for GitHub Actions: this discards local changes."; exit 1; }
WAITS=(${RETRY_WAITS:-120 300})   # seconds before the 2nd and 3rd try

git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"

attempt() {
  git fetch -q origin main && git reset -q --hard origin/main &&
  pip install -q -r requirements.txt &&
  timeout 10m python build_app.py --site &&
  git add site/index.html output/forecast_archive.csv output/wind_grid.json || return 1
  if git diff --cached --quiet; then echo "Nothing changed"; return 0; fi
  git commit -q -m "Forecast refresh $(TZ=America/Toronto date '+%Y-%m-%d %H:%M')" &&
  git push -q origin HEAD:main
}

for n in 1 2 3; do
  echo "== Try $n of 3"
  if attempt; then echo "Done on try $n"; exit 0; fi
  if [ "$n" -lt 3 ]; then echo "Try $n failed; waiting ${WAITS[$((n-1))]} seconds"; sleep "${WAITS[$((n-1))]}"; fi
done
echo "::error::All 3 tries failed; the previous forecast stays up."
exit 1
