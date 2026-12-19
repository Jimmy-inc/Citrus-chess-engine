#!/bin/bash
# cf_profile.sh: where the transformer's time goes on an A4000, and what the
# exact / fused exports (chessformer_fast.py) and two lanes buy in the bot's
# engine. One GPU.
#   sbatch -p general --gres gpu:1 -c 4 --mem=16G --time=0:45:00 -o logs/cf_profile.out cf_profile.sh
cd ~/chessbot || exit 1
echo "== $(hostname) $(date)"; nvidia-smi --query-gpu=name --format=csv,noheader
echo "== A. forward passes in float16 (TorchScript, as the engine runs them)"
./.venv/bin/python - <<'EOF' 2>&1 | grep -v -i warn
import collections, time, torch
from torch.profiler import profile, ProfilerActivity
dev = torch.device("cuda")
nets = ["l12wk_cos_final", "cf6m_swa", "cf6m_swa_fast", "cf6m_swa_fused"]
for name in nets:
    ts = torch.jit.load(f"checkpoints/{name}.ts", map_location=dev).eval().half()
    line = []
    for b in (48, 96, 256):
        x = torch.rand(b, 17, 8, 8, device=dev).round().half()
        with torch.no_grad():
            for _ in range(30): ts(x)
            torch.cuda.synchronize(); t = time.perf_counter()
            for _ in range(200): ts(x)
            torch.cuda.synchronize(); ms = (time.perf_counter() - t) / 200 * 1e3
        line.append(f"batch {b}: {ms:.2f} ms ({b / ms * 1e3:,.0f} pos/s)")
    x = torch.rand(48, 17, 8, 8, device=dev).round().half()
    with torch.no_grad(), profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(20): ts(x)
        torch.cuda.synchronize()
    ev = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    gpu_ms = sum(e.device_time for e in ev) / 1e3 / 20
    print(f"{name:16s} " + " | ".join(line))
    print(f"{'':16s} batch 48: {len(ev) / 20:.0f} GPU kernels a pass, {gpu_ms:.2f} ms of GPU work a pass")
    if name in ("cf6m_swa", "cf6m_swa_fused"):
        by = collections.defaultdict(lambda: [0, 0.0])
        for e in ev:
            k = by[e.name[:70]]; k[0] += 1; k[1] += e.device_time
        tot = sum(v[1] for v in by.values())
        for k, (n, t) in sorted(by.items(), key=lambda kv: -kv[1][1])[:10]:
            print(f"{'':18s}{t / tot:5.1%}  {n / 20:4.0f}x  {k}")
EOF
echo "== B. the bot's engine, 2 s a move, 8 moves (nodes/s per move)"
search() {   # CHECKPOINT BACKEND
  { echo uci; echo "setoption name Checkpoint value $1"; echo "setoption name Backend value $2"
    echo isready; m=""
    for mv in e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6; do
      echo "position startpos moves$m"; echo "go movetime 2000"; sleep 2.6; m="$m $mv"
    done; echo quit; } | ./run_engine_v2cpp_new.sh 2>&1 | grep -E "^info depth|error|not running" \
    | awk '{for(i=1;i<=NF;i++) if($i=="nps") printf "%s ", $(i+1)} /error|not running/{print; exit}'
  echo
}
for v in "checkpoints/l12wk_cos_final.pt torch" "checkpoints/l12wk_cos_final.pt torch+torch" \
         "checkpoints/cf6m_swa.pt torch" "checkpoints/cf6m_swa_fast.ts torch" \
         "checkpoints/cf6m_swa_fused.ts torch" "checkpoints/cf6m_swa_fused.ts torch+torch"; do
  printf "%-40s" "$v:"; search $v
done
echo "== done $(date)"
