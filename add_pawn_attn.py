"""add_pawn_attn.py - insert PawnAttention layers (chessformer.py) into a
trained ChessFormer, function-preserving (Jimmy's idea, Dec 16).

Each layer runs after the named encoder blocks as x + PawnAttention(x): every
square attends only to the squares holding pawns (or a null slot). Its output
projection starts at exactly zero, so the new net computes the same function
as the original (checked here on 2,048 real positions); training then decides
what the layers learn.

    python add_pawn_attn.py --ckpt checkpoints/cf6m_swa.pt --after 2,5 --out checkpoints/cf6m_pa_init.pt
"""
import sys
import numpy as np
import torch
import search_v2
from chessformer import ChessFormerV2
from train_v2 import EVAL_RECORD, to_device


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


src, out = arg("--ckpt"), arg("--out")
after = [int(i) for i in arg("--after", "2,5").split(",")]
torch.manual_seed(int(arg("--seed", 1)))
ck = torch.load(src, map_location="cpu")
assert ck.get("arch") == "cf6m" and not ck.get("pawn_attn")
m = ChessFormerV2(layers=ck.get("blocks", 8), d_model=ck.get("channels", 256), d_ff=ck.get("d_ff", 256),
                  value_channels=ck.get("value_channels", 16), value_hidden=ck.get("value_hidden", 256),
                  pawn_attn=after)
missing, unexpected = m.load_state_dict(ck["model"], strict=False)
assert not unexpected and all(k.startswith("pawn_attn.") for k in missing), (missing[:4], unexpected[:4])
sd = {k: v.contiguous() for k, v in m.state_dict().items()}
blob = {k: v for k, v in ck.items() if k not in ("opt", "scaler", "swa")}
blob.update(model=sd, pawn_attn=after, step=0, best_error=float("inf"), pawn_attn_from=src)
torch.save(blob, out)

a, _ = search_v2.load(src)
b, _ = search_v2.load(out)
recs = np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:2048])
x = to_device(recs, torch.device("cpu"), 400.0)[0]
with torch.no_grad():
    pa, va = a(x)[:2]
    pb, vb = b(x)[:2]
na = sum(p.numel() for p in a.parameters())
nb = sum(p.numel() for p in b.parameters())
print(f"{out}: pawn attention after blocks {after}, parameters {na/1e6:.3f}M -> {nb/1e6:.3f}M; on 2,048 positions "
      f"max |policy diff| {(pa - pb).abs().max().item():.2e}, max |value diff| {(va - vb).abs().max().item():.2e}")
