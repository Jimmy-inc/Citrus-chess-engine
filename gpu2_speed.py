"""Engine speed by backend (Dec 9): one, two-on-one-GPU and two-GPU lanes.

Plays one fixed line and searches each position from move 3 for --time
seconds, as the bot would mid-game (the tree carries over between moves).
Reports nodes/s per position and the median, and the moves chosen.
Usage: gpu2_speed.py LAUNCHER NET BACKEND [BACKEND ...]
"""
import statistics, subprocess, sys, threading, time
import chess, chess.engine

LINE = ("e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 c1e3 e7e5 d4b3 c8e6 "
        "f2f3 f8e7 d1d2 e8g8 e1c1 b8d7 g2g4 b7b5 g4g5 b5b4 c3e2 f6e8 h2h4 a6a5").split()

def gpu_util(stop, samples):
    while not stop.is_set():
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        samples.append([tuple(int(v) for v in line.split(",")) for line in out.strip().splitlines()])
        time.sleep(0.5)

def run(launcher, net, backend, secs):
    eng = chess.engine.SimpleEngine.popen_uci(launcher)
    eng.configure({"Checkpoint": net, "Backend": backend, "CPuct": 2.0})
    eng.ping()
    board, nps, moves = chess.Board(), [], []
    stop, samples = threading.Event(), []
    th = threading.Thread(target=gpu_util, args=(stop, samples)); th.start()
    for i, uci in enumerate(LINE):
        if i >= 4:
            r = eng.analyse(board, chess.engine.Limit(time=secs), info=chess.engine.INFO_ALL)
            nps.append(r.get("nps", 0))     # this search's own simulations a second (not the carried tree)
            moves.append(r["pv"][0].uci() if r.get("pv") else "-")
        board.push_uci(uci)
    stop.set(); th.join(); eng.quit()
    busy = {}
    for s in samples:
        for idx, util, mem in s:
            busy.setdefault(idx, []).append((util, mem))
    util = "  ".join(f"gpu{k} {statistics.mean(u for u, _ in v):.0f}% busy, {max(m for _, m in v)} MiB"
                     for k, v in sorted(busy.items()))
    print(f"{backend:10s} median {statistics.median(nps):8.0f} nodes/s  "
          f"(min {min(nps):.0f}, max {max(nps):.0f})  {util}", flush=True)
    print(f"{'':10s} moves {' '.join(moves)}", flush=True)
    return moves

if __name__ == "__main__":
    launcher, net, backends = sys.argv[1], sys.argv[2], sys.argv[3:]
    for b in backends:
        run(launcher, net, b, 2.0)
