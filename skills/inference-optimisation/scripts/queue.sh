#!/usr/bin/env bash
# Serialized GPU queue: runs bench.py on each config in order, one GPU job at a time across all callers.
#   queue.sh ctl-a cand ctl-b            # interleave controls around each candidate
#   BENCH_FLAGS="--long 131072" queue.sh cand
# Detach long queues so they survive agent/terminal restarts:
#   setsid nohup bash queue.sh ctl-a cand ctl-b > queue.log 2>&1 < /dev/null & disown
# Run from your experiment directory (the one holding configs/ and ledger.jsonl).
# The lock uses flock(1) where it exists (Linux) and perl's flock otherwise (macOS has no flock command).
# With neither, the queue refuses to run: two benchmarks sharing the GPU silently halve both results.
set -u
LOCK=${QUEUE_LOCK:-/tmp/inference-hillclimb.lock}
if [ "${QUEUE_LOCKED:-}" != "$LOCK" ]; then
  if command -v flock >/dev/null; then
    exec 9>"$LOCK"; flock 9
  elif command -v perl >/dev/null; then
    # take the lock on fd 9, keep it open across exec (^F = max fd that stays open), then re-run this script
    QUEUE_LOCKED="$LOCK" exec perl -MFcntl=:flock -e '$^F = 9; open(my $f, ">>", shift) or die "lock: $!";
      flock($f, LOCK_EX) or die "lock: $!"; exec @ARGV or die "exec: $!"' "$LOCK" bash "$0" "$@"
  else
    echo "queue.sh: no flock or perl to lock the GPU queue; refusing to run unserialized" >&2; exit 2
  fi
fi
for n in "$@"; do
  python3 "${BENCH:-$(dirname "$0")/bench.py}" run "configs/$n.json" ${BENCH_FLAGS:-} > "runs-$n.log" 2>&1
  echo "done $n (exit $?): $(tail -c 300 "runs-$n.log" | tr '\n' ' ' | cut -c1-200)"
done
echo QUEUE_DONE "$@"
