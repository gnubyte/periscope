#!/usr/bin/env bash
# Run Python test files one at a time, each into its own log, and keep going after a failure.
#
#   bash .github/scripts/run-tests.sh <python> <log folder> <test file>...     (run from engine/)
#
# Prints one line per file (ok, FAIL or TIME, seconds, the test count). The logs of the files that failed are listed
# in <log folder>/failed.txt, which annotate-failure.sh reads. Exits 1 if any file failed.
#
# Each file may run for TEST_FILE_TIMEOUT seconds (default 900). A file that runs longer is stopped and counts as a
# failure (TIME), and a line saying so is added to the end of its log. While a file runs, its log's path is in
# <log folder>/running.txt; the file is removed at the end, so if it is still there, the step was stopped mid-file
# (a step timeout or a cancel) and annotate-failure.sh shows that log too.
set -uo pipefail
py=$1; logs=$2; shift 2
limit=${TEST_FILE_TIMEOUT:-900}
mkdir -p "$logs"
: > "$logs/failed.txt"

with_limit() {
  # GNU timeout is on the Linux runners. Without it (macOS), run with no limit.
  if command -v timeout > /dev/null 2>&1; then timeout -k 30 "$limit" "$@"; else "$@"; fi
}

status=0
for f in "$@"; do
  name=$(basename "$f" .py)
  log="$logs/$name.log"
  echo "$log" > "$logs/running.txt"
  start=$(date +%s)
  with_limit "$py" -m unittest -v "$f" > "$log" 2>&1
  code=$?
  if [ "$code" -eq 0 ]; then
    result=ok
  else
    result=FAIL; status=1
    echo "$log" >> "$logs/failed.txt"
    if [ "$code" -eq 124 ] || [ "$code" -eq 137 ]; then   # timeout's exit codes: stopped, or killed 30 s later
      result=TIME
      printf '\n%s\n' "TIMED OUT: stopped after $limit s (TEST_FILE_TIMEOUT). The last test started above did not finish." >> "$log"
    fi
  fi
  summary=$(grep -E '^(Ran [0-9]+ tests? in|OK|FAILED)' "$log" | tr '\n' ' ')
  [ "$result" = TIME ] && summary="stopped after $limit s"
  printf '%-4s %-28s %4ss  %s\n' "$result" "$name" "$(( $(date +%s) - start ))" "$summary"
done
rm -f "$logs/running.txt"
exit $status
