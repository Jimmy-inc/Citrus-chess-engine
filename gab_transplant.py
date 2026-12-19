"""gab_transplant.py --ckpt checkpoints/cf6m_swa.pt --out checkpoints/cf6m_gab_init.pt
(Dec 17) Moves a Shaw-attention cf6m into the Geometric Attention Bias
architecture (chessformer.GABAttention): every weight whose name and shape match
is copied (embedding, QKV and output projections, FFNs, norms, heads); the Shaw
tables a_q / a_k / a_v are dropped except their position-only product, which
becomes the static relative bias; the GAB generator and shared templates
start fresh. Not function-preserving: attention loses its relative-position terms,
so the net must recover by fine-tuning. Reports how far it starts from the
original on 2,048 yardstick positions."""
import sys
import numpy as np
import torch
import search_v2
from chessformer import ChessFormerV2
from train_v2 import EVAL_RECORD, to_device


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


src_path, out = arg("--ckpt"), arg("--out")
torch.manual_seed(1)
ckpt = torch.load(src_path, map_location="cpu", weights_only=False)
assert ckpt.get("arch") == "cf6m" and not ckpt.get("pawn_attn")
kw = dict(layers=ckpt.get("blocks", 8), d_model=ckpt.get("channels", 256),
          d_ff=ckpt.get("d_ff", 256), value_channels=ckpt.get("value_channels", 16),
          value_hidden=ckpt.get("value_hidden", 256))
new = ChessFormerV2(pos_enc="gab", **kw)
src = ckpt["model"]
dst = new.state_dict()
copied, dropped = [], []
for k, v in src.items():
    if k in dst and dst[k].shape == v.shape:
        dst[k] = v.clone(); copied.append(k)
    else:
        dropped.append(k)
# Shaw's position-only term a^Q.a^K depends only on the squares' offset, so it
# maps exactly onto the static relative bias (scaled as the logits were).
for i in range(kw["layers"]):
    aq, ak = src[f"blocks.{i}.attn.a_q"], src[f"blocks.{i}.attn.a_k"]   # (225, H, Dh)
    dst[f"blocks.{i}.attn.rel_bias"] = (aq * ak).sum(-1).t() / aq.shape[-1] ** 0.5
fresh = [k for k in dst if k not in src and not k.endswith("rel_bias")]
new.load_state_dict(dst)
n_copied = sum(src[k].numel() for k in copied)
print(f"copied {len(copied)} tensors ({n_copied/1e6:.2f}M), dropped {len(dropped)} "
      f"({sum(src[k].numel() for k in dropped)/1e6:.3f}M: {sorted(set(k.split('.')[-1] for k in dropped))}), "
      f"fresh {len(fresh)} ({sum(dst[k].numel() for k in fresh)/1e6:.3f}M)")

blob = {k: v for k, v in ckpt.items() if k not in ("model", "optimizer", "scaler", "swa")}
blob.update(model=new.state_dict(), step=0, pos_enc="gab", gab_from=src_path)
torch.save(blob, out)
print(f"wrote {out}")

orig, _ = search_v2.load(src_path)
back, _ = search_v2.load(out)
recs = np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:2048])
X, *_ = to_device(recs, torch.device("cpu"), 400.0)
with torch.no_grad():
    p0, v0 = orig.eval()(X)
    p1, v1 = back.eval()(X)
print(f"vs original on 2,048 positions: same top move {(p0.argmax(1) == p1.argmax(1)).float().mean()*100:.1f}%, "
      f"mean |value diff| {(v0 - v1).abs().mean():.4f}")
