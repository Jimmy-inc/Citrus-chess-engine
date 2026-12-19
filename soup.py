"""
soup.py - a greedy "model soup" of v2 checkpoints (Wortsman et al., 2022).

Nets fine-tuned from the same parent can be averaged weight by weight into
one net, at the cost of a single net. The greedy recipe:

  1. score every candidate on held-out positions
  2. start the soup with the best one
  3. try adding each next candidate, best first; keep it only if the
     soup's held-out score improves

so weaker ingredients get in only when they actually help, and the soup is
never worse than the best single candidate on the held-out score.

All candidates must descend from the same weights - here mix_best and its
fine-tunes (the v3 runs), and optionally its parent v2_best. Averaging nets
trained separately gives nonsense, however good each is.

BatchNorm statistics are averaged along with the weights. Recomputing them
on training positions afterwards (--recal, the usual recipe for averaged
weights) made things worse when tested on the Mac (Oct 16): it raised
mix_best's own held-out loss from 1.186 to 1.274 with no averaging at all,
while the plain average of mix_best and v3A_ep3 with averaged statistics
scored 1.174, level with the better of the two. So it is off by default;
with --recal the run also reports what it does to the final soup.

Score: held-out loss, the training objective itself - cross-entropy against
Stockfish's move plus squared value error - averaged over two sets:
  ordinary  the last --val records of evals_d22.bin (train_v2's held-out
            slice)
  hard      self-play weakness positions no candidate trained on
            (--hard, e.g. data/weak_sp5_new.bin from the sp5 games)
Top-move agreement and value error are reported too. Held-out numbers have
misled this project before; the soup still has to win games.

Usage:
    python soup.py --candidates checkpoints/mix_best.pt,checkpoints/v3A_ep3.pt,... \\
        --data data/evals_d22.bin --hard data/weak_sp5_new.bin \\
        --out checkpoints/soup.pt
"""

import copy
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from train_v2 import (ChessNetV2, head_sizes, EVAL_RECORD, amp_dtype, arg,
                      device_supports_amp, pick_device, to_device)


def load_state(path, device):
    ckpt = torch.load(path, map_location=device)
    if ckpt.get("encoding") != "v2":
        sys.exit(f"{path} is not a v2 checkpoint")
    return ckpt


def build(state, blocks, channels, device):
    model = ChessNetV2(blocks, channels, **head_sizes(state)).to(device)
    model.load_state_dict(state)
    return model.eval()


def average(states):
    """Element-wise mean of the weights and BatchNorm statistics."""
    out = {}
    for key in states[0]:
        tensors = [s[key] for s in states]
        if tensors[0].is_floating_point():
            out[key] = sum(t.float() for t in tensors) / len(tensors)
        else:
            out[key] = tensors[0].clone()          # num_batches_tracked
    return out


@torch.no_grad()
def recalibrate(model, calib, device, batch=512):
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None
    model.train()
    for i in range(0, len(calib), batch):
        x, _, _, _ = to_device(calib[i:i + batch], device, 400.0)
        model(x)
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.momentum = 0.1
    model.eval()


@torch.no_grad()
def score(model, sets, device, use_amp, dtype, batch=1024):
    """Per set: loss (policy CE + value MSE), top-move agreement, value error."""
    out = {}
    for name, val in sets.items():
        ce = mse = mae = top = 0.0
        valid_n = 0
        for i in range(0, len(val), batch):
            x, target, value, valid = to_device(val[i:i + batch], device, 400.0)
            with torch.autocast("cuda", dtype=dtype, enabled=use_amp):
                policy, predicted = model(x)
            policy, predicted = policy.float(), predicted.float()
            if bool(valid.any()):
                ce += F.cross_entropy(policy[valid], target[valid],
                                      reduction="sum").item()
                top += (policy.argmax(1)[valid] == target[valid]).sum().item()
                valid_n += int(valid.sum().item())
            mse += ((predicted - value) ** 2).sum().item()
            mae += (predicted - value).abs().sum().item()
        n = len(val)
        out[name] = {"loss": ce / max(valid_n, 1) + mse / n,
                     "top": top / max(valid_n, 1), "mae": mae / n}
    out["loss"] = float(np.mean([out[k]["loss"] for k in sets]))
    return out


def show(label, s, sets):
    parts = [f"{name}: loss {s[name]['loss']:.4f} top {s[name]['top']:.2%} "
             f"value err {s[name]['mae']:.4f}" for name in sets]
    print(f"  {label:<28} mean loss {s['loss']:.4f} | " + " | ".join(parts),
          flush=True)


def main():
    cands = [c for c in (arg("--candidates") or "").split(",") if c]
    data_path = arg("--data")
    if len(cands) < 2 or not data_path:
        print(__doc__)
        sys.exit(1)
    hard_path = arg("--hard")
    out_path = arg("--out", "checkpoints/soup.pt")
    n_val = arg("--val", 200_000, int)
    n_calib = arg("--calib", 32_768, int)
    seed = arg("--seed", 0, int)
    recal = "--recal" in sys.argv

    device = pick_device()
    use_amp = device_supports_amp()
    dtype = amp_dtype()
    rng = np.random.default_rng(seed)

    data = np.memmap(data_path, dtype=EVAL_RECORD, mode="r")
    n_val = min(n_val, len(data) // 100)
    train_part = data[:-n_val]
    sets = {"ordinary": np.array(data[-n_val:])}
    if hard_path:
        hard = np.memmap(hard_path, dtype=EVAL_RECORD, mode="r")
        pick = np.sort(rng.choice(len(hard), min(n_val, len(hard)), replace=False))
        sets["hard"] = np.array(hard[pick])
    calib = np.array(train_part[np.sort(rng.choice(len(train_part), n_calib,
                                                   replace=False))])
    print(f"device {device} | held-out: " + ", ".join(
        f"{k} {len(v):,}" for k, v in sets.items())
        + (f" | BatchNorm recomputed on {len(calib):,} training positions\n" if recal
       else " | BatchNorm statistics averaged with the weights\n"))

    t0 = time.time()
    states, scores = {}, {}
    blocks = channels = None
    print("candidates:")
    for path in cands:
        ckpt = load_state(path, device)
        b, c = ckpt.get("blocks", 12), ckpt.get("channels", 256)
        if blocks is None:
            blocks, channels = b, c
        elif (b, c) != (blocks, channels):
            sys.exit(f"{path} is {b}x{c}, not {blocks}x{channels}")
        states[path] = {k: v.to(device) for k, v in ckpt["model"].items()}
        scores[path] = score(build(states[path], blocks, channels, device),
                             sets, device, use_amp, dtype)
        show(path.split("/")[-1], scores[path], sets)

    order = sorted(cands, key=lambda p: scores[p]["loss"])
    soup = [order[0]]
    best = scores[order[0]]
    print(f"\ngreedy, starting from {order[0].split('/')[-1]}:")
    for path in order[1:]:
        trial = soup + [path]
        model = build(average([states[p] for p in trial]), blocks, channels, device)
        if recal:
            recalibrate(model, calib, device)
        s = score(model, sets, device, use_amp, dtype)
        kept = s["loss"] < best["loss"]
        show(("+ " if kept else "  ") + path.split("/")[-1]
             + (" kept" if kept else " no"), s, sets)
        if kept:
            soup, best = trial, s

    final = build(average([states[p] for p in soup]), blocks, channels, device)
    if recal and len(soup) > 1:
        recalibrate(final, calib, device)
    final_score = score(final, sets, device, use_amp, dtype)
    if not recal and len(soup) > 1:
        probe = build(average([states[p] for p in soup]), blocks, channels, device)
        recalibrate(probe, calib, device)
        show("(soup with BN recomputed)", score(probe, sets, device, use_amp, dtype), sets)
    print(f"\nsoup of {len(soup)}: " + ", ".join(p.split('/')[-1] for p in soup))
    show("soup", final_score, sets)
    show("best single: " + order[0].split('/')[-1], scores[order[0]], sets)
    mix = next((p for p in cands if p.endswith("mix_best.pt")), None)
    if mix:
        show("mix_best", scores[mix], sets)

    torch.save({"model": {k: v.cpu() for k, v in final.state_dict().items()},
                "step": 0, "blocks": blocks, "channels": channels,
                "encoding": "v2", "scale": 400.0, "best_error": 0.0,
                "soup": soup}, out_path)
    print(f"\nwrote {out_path}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
