"""gate_check_val.py - scores cf6m's gates on a held-out eval file (default the
Lichess yardstick, evals_d22_valtail.bin: the held-out tail of the 288.7M
Lichess evals cf6m trained on), against tanh(cp / 400). The value scored is the
raw mix the engine plays, v_sf + w (v_bt4' - v_sf), v_bt4' = the BT4 head after
the gate's bt4_rescale; the result-trained gates' calibration is not applied.
    python -u gate_check_val.py checkpoints/cf6m_gate.pt checkpoints/cf6m_gate_eval.pt ...
"""
import sys
import numpy as np
import torch
from train_gate_cf import Gate, features, load_two_head
from train_v2 import EVAL_RECORD, arg

val = arg("--val", "data/evals_d22_valtail.bin")
gates = [a for a in sys.argv[1:] if a.endswith(".pt")]
device = torch.device("cuda" if torch.cuda.is_available() else "mps")
recs = np.array(np.memmap(val, dtype=EVAL_RECORD, mode="r"))
target = torch.from_numpy(np.tanh(recs["cp"].astype(np.float32) / 400.0))
heads_ckpt = torch.load(gates[0], map_location="cpu")["heads_ckpt"]
m, _ = load_two_head(heads_ckpt, device)
P, VS, VB, NP = features(m, recs, device)
print(f"{val}: {len(recs):,} positions, heads {heads_ckpt}")

def score(name, v):
    e = v - target
    print(f"  {name:34s} MSE {(e ** 2).mean():.5f}  mean |error| {e.abs().mean():.4f}")

score("SF head (cf6m_swa's own)", VS)
score("BT4 head", VB)
for path in gates:
    g = torch.load(path, map_location="cpu")
    assert g["heads_ckpt"] == heads_ckpt
    k = g.get("bt4_rescale", 1.0)
    vb = torch.tanh(k * torch.atanh(VB.clamp(-0.999, 0.999))) if k != 1.0 else VB
    gate = Gate(); gate.load_state_dict(g["gate"]); gate.eval()
    with torch.no_grad():
        w = torch.cat([gate(P[i:i + 65536].float(), VS[i:i + 65536], vb[i:i + 65536])
                       for i in range(0, len(VS), 65536)])
    tag = path.split("/")[-1][:-3]
    if k != 1.0:
        score(f"BT4 head rescaled x{k:.3f}", vb)
    score(f"{tag} constant w {g['const_w']:.3f}", VS + g["const_w"] * (vb - VS))
    score(f"{tag} gate (mean w {w.mean():.3f})", VS + w * (vb - VS))
