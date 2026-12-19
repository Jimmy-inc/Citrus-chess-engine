"""qeval_check.py - Quiesce 2 in the engine against the same net from Python (Dec 11).

For yardstick positions, `v2cpp qeval NET.ts` prints the net's raw value and the
quiescence value the engine computes (max over the legal captures, in check over
all legal moves, of the net's third output Q). Here the same TorchScript file
runs from Python in float16 on the GPU, the moves come from python-chess, and
the two are compared position by position.

    python qeval_check.py BINARY NET.ts [N]
"""
import subprocess, sys, tempfile
import numpy as np
import torch
sys.path.insert(0, ".")
from encoding_v2 import encode_boards, policy_indices
from mine_hard import board_of
from train_v2 import EVAL_RECORD

binary, net_path = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 4800
recs = np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")
boards = []
for r in recs:
    b = board_of(r)
    if b.is_valid() and any(True for _ in b.legal_moves):
        boards.append(b)
    if len(boards) >= n:
        break
with tempfile.NamedTemporaryFile("w", suffix=".fen", delete=False) as f:
    f.write("\n".join(b.fen() for b in boards) + "\n")
out = subprocess.run([binary, "qeval", net_path, f.name], capture_output=True, text=True)
rows = [l.split(" | ") for l in out.stdout.splitlines() if " | " in l]
eng = {r[0]: (float(r[1]), float(r[2])) for r in rows}

dev = torch.device("cuda")
net = torch.jit.load(net_path, map_location=dev).half().eval()
raw_d, q_d, worst, changed = [], [], 0.0, 0
with torch.no_grad():
    for a in range(0, len(boards), 48):
        bs = boards[a:a + 48]
        pol, v, q = net(encode_boards(bs).to(dev).half())
        v, q = v.float().cpu().numpy(), q.float().cpu().numpy()
        for i, b in enumerate(bs):
            legal = list(b.legal_moves)
            sel = legal if b.is_check() else [m for m in legal if b.is_capture(m)]
            _, idx = policy_indices(b, sel)
            best = max((q[i, k] for k in idx), default=-np.inf)
            qv = best if b.is_check() else max(v[i], best)
            e_raw, e_q = eng[b.fen()]
            raw_d.append(abs(e_raw - v[i]))
            q_d.append(abs(e_q - qv))
            changed += abs(qv - v[i]) > 1e-6
raw_d, q_d = np.array(raw_d), np.array(q_d)
print(f"{len(rows)} engine rows for {len(boards)} positions; raw value |diff| max {raw_d.max():.2e} "
      f"mean {raw_d.mean():.2e}; quiescence value |diff| max {q_d.max():.2e} mean {q_d.mean():.2e}; "
      f"quiescence changed the value in {changed / len(boards):.1%}")
print("PASS" if len(rows) == len(boards) and q_d.max() < 2e-3 else "FAIL")
