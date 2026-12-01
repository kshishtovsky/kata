#!/usr/bin/env bash
# kata benchmark matrix, run on the machine recorded in docs/build.md sec.1.
# Every line is one real invocation; the log is the evidence for docs/performance.md.
# Usage: bench-matrix.sh <model.gguf> <build-dir> <log>
set -u
M="$1"; B="$2"; LOG="$3"
T=/tmp/toks8k.bin
: > "$LOG"
say() { echo "$@" | tee -a "$LOG"; }
run() { say "\$ $*"; "$@" >> "$LOG" 2>&1; say "exit=$?"; }

say "=== environment ==="
uname -r >> "$LOG" 2>&1
lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core\(s\)" >> "$LOG" 2>&1
free -b | awk 'NR==2{print "MemTotal_bytes="$2}' >> "$LOG"
g++ --version | head -1 >> "$LOG"

say "=== decode: threads x context, greedy (deterministic) ==="
for th in 1 6 12; do
  for ctx in 512 2048 8192; do
    say "--- threads=$th n_ctx=$ctx ---"
    "$B/kata_run" "$M" --tokens-file "$T" --n-ctx "$ctx" --threads "$th" --greedy 16 \
      --profile >> "$LOG" 2>&1
    echo "rc=$?" >> "$LOG"
  done
done

say "=== decode: peak RSS (threads=6, n_ctx=8192) ==="
( /usr/bin/env bash -c 'ulimit -v unlimited; exec "$0" "$@"' "$B/kata_run" "$M" \
  --tokens-file "$T" --n-ctx 8192 --threads 6 --greedy 16 >> "$LOG" 2>&1 ) &
pid=$!
peak=0
while kill -0 "$pid" 2>/dev/null; do
  v=$(awk '/VmHWM/{print $2}' /proc/$pid/status 2>/dev/null)
  [ -n "${v:-}" ] && [ "$v" -gt "$peak" ] && peak=$v
  sleep 0.3
done
wait "$pid"; echo "VmHWM_kib=$peak rc=$?" >> "$LOG"

say "=== prefill: prompt length sweep (threads=6) ==="
for n in 168 512 1024 2048 4096; do
  head -c $((n*4)) /tmp/toks8k.bin > /tmp/toks_n.bin
  say "--- prefill tokens=$n ---"
  "$B/kata_run" "$M" --tokens-file /tmp/toks_n.bin --n-ctx 8192 --threads 6 --greedy 1 \
    >> "$LOG" 2>&1
  echo "rc=$?" >> "$LOG"
done

say "=== ubatch sweep (threads=6, 2048-token prompt) ==="
head -c 8192 /tmp/toks8k.bin > /tmp/toks2048.bin
for ub in 128 256 512 1024 2048; do
  say "--- ubatch=$ub ---"
  "$B/kata_run" "$M" --tokens-file /tmp/toks2048.bin --n-ctx 4096 --threads 6 \
    --ubatch "$ub" --greedy 1 >> "$LOG" 2>&1
  echo "rc=$?" >> "$LOG"
done

say "=== int8 V-cache A/B (threads=6, n_ctx=8192, greedy 16) ==="
for kv in "" "--kv-int8 0"; do
  say "--- kv='$kv' ---"
  "$B/kata_run" "$M" --tokens-file "$T" --n-ctx 8192 --threads 6 --greedy 16 $kv \
    >> "$LOG" 2>&1
  echo "rc=$?" >> "$LOG"
done

say "=== perplexity gate (kata_ppl) ==="
for ctx in 512 2048; do
  say "--- n_ctx=$ctx max_tokens=1024 ---"
  "$B/kata_ppl" "$M" "$T" "$ctx" 1024 >> "$LOG" 2>&1
  echo "rc=$?" >> "$LOG"
done

say "=== expert routing heat (kata_heat, chi-square) ==="
"$B/kata_heat" "$M" "$T" 168 --gen 32 >> "$LOG" 2>&1; echo "rc=$?" >> "$LOG"

say "=== heatmap save + placement tool ==="
"$B/kata_run" "$M" --tokens-file "$T" --n-ctx 2048 --threads 6 --greedy 8 \
  --save-heatmap /tmp/heat.bin >> "$LOG" 2>&1
echo "rc=$?" >> "$LOG"
ls -la /tmp/heat.bin >> "$LOG" 2>&1

say "=== microbenches (CPU) ==="
for cmd in \
  "$B/bench_gemv --rows 64 --cols 4096 --iters 40 --threads 6" \
  "$B/bench_gemv --rows 2048 --cols 4096 --mb 512 --iters 20 --threads 6" \
  "$B/bench_norm --rows 32 --cols 2048 --iters 50" \
  "$B/bench_rope --heads 16 --head-dim 64 --pos 128 --iters 100" \
  "$B/bench_attn --heads 32 --kv-heads 8 --head-dim 64 --iters 20" \
  "$B/bench_gemm --threads 6" \
  "$B/bench_msweep 6"
do
  say "--- $cmd ---"
  $cmd >> "$LOG" 2>&1
  echo "rc=$?" >> "$LOG"
done

say "=== server smoke (CPU) ==="
"$B/kata_run" "$M" --serve --host 127.0.0.1 --port 18081 --n-ctx 1024 --threads 6 \
  > /tmp/serve2.log 2>&1 &
sp=$!
sleep 10
say "GET /health -> $(curl -sS -m 10 http://127.0.0.1:18081/health)"
say "GET /v1/models -> $(curl -sS -m 10 http://127.0.0.1:18081/v1/models)"
say "GET /v1/chat/completions (stream=false)"
curl -sS -m 120 -X POST http://127.0.0.1:18081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"lfm2","messages":[{"role":"user","content":"Name the capital of France in one word."}],"max_tokens":16,"stream":false,"temperature":0}' \
  >> "$LOG" 2>&1
echo "rc=$?" >> "$LOG"
say "POST stream=true (SSE, first 6 lines)"
curl -sS -N -m 60 -X POST http://127.0.0.1:18081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"lfm2","messages":[{"role":"user","content":"Count to five."}],"max_tokens":12,"stream":true,"temperature":0}' \
  >> "$LOG" 2>&1
echo "rc=$?" >> "$LOG"
kill "$sp" 2>/dev/null; wait "$sp" 2>/dev/null
say "=== banner ==="
cat /tmp/serve2.log >> "$LOG"
say "=== done ==="
