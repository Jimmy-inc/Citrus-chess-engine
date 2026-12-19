"""export_gab.py --ckpt X.pt [--out X_plain.ts]: TorchScript export of a GAB ChessFormer
(pos_enc "gab"), whose plain module is already one fused attention call a layer, so it
is traced as it is (FastChessFormer assumes Shaw tables). Checks the trace against the
module on random planes and 2,048 yardstick positions, as chessformer_fast does."""
import sys, json, numpy as np, torch
sys.path.insert(0, ".")
import search_v2


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        p, v = self.m(x)[:2]
        return p, v.reshape(-1)


def main():
    arg = lambda n, d=None: sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
    ckpt_path = arg("--ckpt")
    out_path = arg("--out", ckpt_path[:-3] + "_plain.ts")
    model, ckpt = search_v2.load(ckpt_path)
    assert ckpt.get("pos_enc") == "gab", "not a GAB checkpoint"
    model.cpu().eval()
    w = Wrap(model).eval()
    with torch.no_grad():
        traced = torch.jit.trace(w, torch.zeros(2, 17, 8, 8), check_trace=False)
        from train_v2 import EVAL_RECORD, to_device
        recs = np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:2048])
        for x in [torch.rand(37, 17, 8, 8).round(), to_device(recs, torch.device("cpu"), 400.0)[0]]:
            p0, v0 = w(x)
            p1, v1 = traced(x)
            print(f"  batch {len(x)}: max |policy diff| {(p0 - p1).abs().max().item():.2e}, "
                  f"max |value diff| {(v0 - v1).abs().max().item():.2e}, "
                  f"same top move {(p0.argmax(1) == p1.argmax(1)).float().mean().item():.2%}", flush=True)
    meta = {"checkpoint": ckpt_path, "step": ckpt.get("step", 0), "variant": "gab-plain"}
    traced.save(out_path, _extra_files={"meta.json": json.dumps(meta)})
    print(f"{ckpt_path} -> {out_path}")


if __name__ == "__main__":
    main()
