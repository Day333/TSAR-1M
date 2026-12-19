#!/bin/bash
set -u
cd "$(dirname "$0")/../.."

PY=${PYTHON:-python}
UNI_JOBS=${UNI_JOBS:-8}
OUT=data/TSAR-1M
LOG=$OUT/logs
mkdir -p "$LOG"
: > "$LOG/failed.txt"

run_one() {
    local kind=$1 src=$2
    local log="$LOG/${kind}_${src//,/_}.log"
    local t0=$SECONDS
    if "$PY" "dataset/preprocess/preprocess_${kind}.py" --source "$src" > "$log" 2>&1; then
        echo "[ok]   $kind $src ($((SECONDS - t0))s)"
    else
        echo "[FAIL] $kind $src -> $log"
        echo "$kind $src" >> "$LOG/failed.txt"
    fi
}
export -f run_one
export PY LOG

echo "python: $("$PY" -c 'import sys; print(sys.executable)')"
echo "output: $OUT/   logs: $LOG/"
start=$SECONDS

( for d in data/Uni/*/; do basename "$d"; done |
    xargs -P "$UNI_JOBS" -I{} bash -c 'run_one uni "$1"' _ {} ) &
uni_pid=$!

for d in data/Multi/*/; do
    run_one multi "$(basename "$d")"
done
wait "$uni_pid"

echo
echo "==== verify"
"$PY" dataset/preprocess/preprocess_uni.py --verify > "$LOG/verify_uni.log" 2>&1
"$PY" dataset/preprocess/preprocess_multi.py --verify > "$LOG/verify_multi.log" 2>&1
grep -h "OVERALL" "$LOG/verify_uni.log" "$LOG/verify_multi.log"

echo
echo "==== samples"
"$PY" - "$OUT" <<'EOF'
import glob, json, os, sys
out = sys.argv[1]
tot = {"TSAD_train": 0, "TSAD_val": 0, "TSAD_test": 0}
for kind in ("uni", "multi"):
    files = sorted(glob.glob(os.path.join(out, kind, "*.json")))
    sub = {k: 0 for k in tot}
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        for k in tot:
            sub[k] += sum(1 for v in d.get(k, {}).values() if v)
    for k in tot:
        tot[k] += sub[k]
    print("%-5s %2d files  train %8d  val %7d  test %7d  total %8d"
          % (kind, len(files), sub["TSAD_train"], sub["TSAD_val"], sub["TSAD_test"], sum(sub.values())))
print("all   %2s        train %8d  val %7d  test %7d  total %8d"
      % ("", tot["TSAD_train"], tot["TSAD_val"], tot["TSAD_test"], sum(tot.values())))
EOF

echo
echo "time: $(( (SECONDS - start) / 60 )) min $(( (SECONDS - start) % 60 )) s"
if [ -s "$LOG/failed.txt" ]; then
    echo "FAILED sources (see logs):"; cat "$LOG/failed.txt"
    exit 1
fi
echo "all sources done"
