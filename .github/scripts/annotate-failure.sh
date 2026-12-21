#!/usr/bin/env bash
# Show why a job failed as GitHub annotations, so the reason can be read from the check run (its annotations)
# without opening the log.
#
#   bash .github/scripts/annotate-failure.sh <name> <log folder or log file> [failure|cancelled|warning]
#
# The third argument is normally ${{ job.status }}. "failure" (the default) prints errors. "cancelled" (the job was
# cancelled or ran out of time) and "warning" print warnings.
#
# Which logs, for a folder:
#   1. a test file that was still running when its step stopped (run-tests.sh leaves its path in running.txt);
#   2. the test files that failed (run-tests.sh lists them in failed.txt);
#   3. if neither, the newest log in the folder or below it (the step that failed).
# Of each log it shows about 3500 bytes: the failures of a Python unittest log (from the first one), the failing tests
# of a Node test log ("not ok" blocks), or else the end of the log.
set -uo pipefail
job=$1; dir=$2; status=${3:-failure}
max=3500
level=error
case "$status" in cancelled|warning) level=warning ;; esac
esc=$(printf '\033')

excerpt() {
  local f=$1
  if grep -q '^ *not ok ' "$f"; then
    awk '/^ *not ok /{on=1} on{print} on && /^ *\.\.\.$/{on=0}' "$f" | head -c "$max"
    echo; grep -E '^# (tests|pass|fail|skipped) ' "$f"
  elif grep -q '^======' "$f"; then
    sed -n '/^======/,$p' "$f" | head -c $((max - 300))
    echo; echo '...'; tail -n 4 "$f"
  else
    tail -c "$max" "$f"
  fi
}

annotate() {   # <log> <note to put first, or "">
  local f=$1 note=$2 msg title
  # Workflow commands need % and line breaks escaped in the message; colour codes and CRs are dropped. A title also
  # needs : and , escaped.
  msg=$( { [ -n "$note" ] && echo "$note"; excerpt "$f"; } | tr -d '\r' \
        | sed -e "s/${esc}\[[0-9;]*[A-Za-z]//g" -e 's/%/%25/g' | awk '{ printf "%s%%0A", $0 }')
  title=$(printf '%s: %s' "$job" "$(basename "$f")" | sed -e 's/%/%25/g' -e 's/:/%3A/g' -e 's/,/%2C/g')
  echo "::$level title=$title::$msg"
}

if [ -f "$dir" ]; then
  annotate "$dir" ""
  exit 0
fi

shown=0
# 1. Cut off mid-file.
while IFS= read -r marker; do
  f=$(head -n 1 "$marker")
  if [ -f "$f" ]; then
    annotate "$f" "This test file was still running when the step stopped (a timeout or a cancel). The end of its log:"
    shown=1
  fi
done < <(find "$dir" -name running.txt -size +0 2>/dev/null)
# 2. Test files that failed.
while IFS= read -r list; do
  while IFS= read -r f; do
    if [ -n "$f" ] && [ -f "$f" ]; then annotate "$f" ""; shown=1; fi
  done < "$list"
done < <(find "$dir" -name failed.txt -size +0 2>/dev/null)
# 3. Otherwise the newest log.
if [ "$shown" -eq 0 ]; then
  all=$(find "$dir" -name '*.log' 2>/dev/null)
  newest=
  # shellcheck disable=SC2012,SC2086  # our own log names (no spaces); macOS find has no -printf to sort by time
  [ -n "$all" ] && newest=$(ls -t $all | head -n 1)
  if [ -n "$newest" ]; then
    annotate "$newest" ""
  else
    echo "::$level title=$job::It stopped before writing a log. Open the step that failed."
  fi
fi
exit 0
