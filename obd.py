"""
obd.py - Optimal Brain Damage (LeCun, Denker & Solla 1990) on a v2 net:
how much of the net can be cut, and does a curvature-aware choice of what to
cut beat simpler ones? One-shot pruning, no retraining: it measures the
scores, not a finished small net.

Saliency. Removing parameter w_k changes the loss by about 1/2 h_kk w_k^2
(the net sits near a minimum, so the first-order term is ~0), where h_kk is
the loss's curvature along w_k. h_kk is estimated by the empirical Fisher,
the mean of the squared per-position gradient (exact per position: one
position per backward pass, BatchNorm in eval mode). The loss is train_v2's:
policy cross-entropy against Stockfish's move plus squared value error
against tanh(cp / 400).

Two experiments share that pass:

  weights   classic OBD: every conv and linear weight (BatchNorm and biases
            kept) ranked globally by 1/2 F w^2, the lowest fraction zeroed.
            Compared with global magnitude (w^2) and random choice, and
            both scores per layer (the same fraction cut from every layer,
            ranked within it: the choice of weights without the choice of
            how much each layer loses). Zeroed
            weights do not make the net faster (dense kernels multiply the
            zeros); this measures redundancy
  channels  OBD for whole channels, which does shrink the net: each channel
            gets a gate m = 1 on its activation, and removing it is m -> 0,
            so its saliency is 1/2 E[(dL/dm)^2] (Theis et al. 2018, "Fisher
            pruning"). Three kinds: residual-stream channels (one gate used
            after the stem and after every block, as removing a stream
            channel removes it everywhere), each block's middle channels
            (the same fraction cut in every block, as prune_distill.py does),
            and the policy head's hidden channels. Compared with
            prune_distill.py's Wanda scores (activation x reading weights),
            magnitude (the reading weights alone) and random choice

Each cut is scored on held-out positions (the start of the Lichess
yardstick) as top-move agreement with Stockfish and value error, both raw
and after recomputing BatchNorm statistics on the calibration positions,
since the old statistics no longer fit a cut net.

Usage:
    python obd.py --ckpt checkpoints/l10h5_best.pt --data data/evals_d22.bin \\
        --val data/evals_d22_valtail.bin [--calib 8192] [--eval 20480]
"""

import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from encoding_v2 import POLICY_SIZE
from train_v2 import EVAL_RECORD, arg, to_device
from prune_distill import load_teacher, weight_norm_in

SCALE = 400.0


def gated_forward(model, x, g_stream=None, g_mid=None, g_pol=None):
    """ChessNetV2.forward with optional channel gates (None = all ones)."""
    def gate(t, g):
        return t if g is None else t * g[None, :, None, None]
    h = gate(model.stem(x), g_stream)
    for b, block in enumerate(model.blocks):
        mid = gate(F.relu(block.bn1(block.conv1(h))), None if g_mid is None else g_mid[b])
        h = gate(F.relu(h + block.bn2(block.conv2(mid))), g_stream)
    hidden = gate(model.policy[2](model.policy[1](model.policy[0](h))), g_pol)
    policy = model.policy[3](hidden).permute(0, 2, 3, 1).reshape(-1, POLICY_SIZE)
    value = model.value_fc(model.value_conv(h).flatten(1)).squeeze(1)
    return policy, value


def prunable(model):
    """(name, parameter) for every conv and linear weight."""
    return [(n, p) for n, p in model.named_parameters()
            if n.endswith("weight") and p.dim() >= 2]


def saliencies(model, calib, device):
    """Empirical Fisher diagonal for the weights, and gate saliencies."""
    weights = prunable(model)
    for _, p in weights:
        p.requires_grad_(True)
    fisher = [torch.zeros_like(p) for _, p in weights]
    width, n_blocks = model.channels, len(model.blocks)
    pol_width = model.policy[0].out_channels
    g_stream = torch.ones(width, device=device, requires_grad=True)
    g_mid = torch.ones(n_blocks, width, device=device, requires_grad=True)
    g_pol = torch.ones(pol_width, device=device, requires_grad=True)
    s_stream = torch.zeros(width, device=device)
    s_mid = torch.zeros(n_blocks, width, device=device)
    s_pol = torch.zeros(pol_width, device=device)
    n = 0
    t0 = time.time()
    for i in range(len(calib)):
        x, target, value, valid = to_device(calib[i:i + 1], device, SCALE)
        policy, v = gated_forward(model, x, g_stream, g_mid, g_pol)
        loss = F.mse_loss(v.float(), value)
        if bool(valid[0]):
            loss = loss + F.cross_entropy(policy.float(), target)
        params = [p for _, p in weights] + [g_stream, g_mid, g_pol]
        grads = torch.autograd.grad(loss, params)
        with torch.no_grad():
            for f, g in zip(fisher, grads[:len(weights)]):
                f.add_(g * g)
            s_stream.add_(grads[-3] ** 2)
            s_mid.add_(grads[-2] ** 2)
            s_pol.add_(grads[-1] ** 2)
        n += 1
        if n % 2048 == 0:
            print(f"  fisher: {n:,} positions ({time.time() - t0:.0f}s)", flush=True)
    for _, p in weights:
        p.requires_grad_(False)
    with torch.no_grad():
        w_sal = [0.5 * (f / n) * p.detach() ** 2 for f, (_, p) in zip(fisher, weights)]
    return (w_sal, [f / n for f in fisher],
            0.5 * s_stream / n, 0.5 * s_mid / n, 0.5 * s_pol / n)


@torch.no_grad()
def activations(model, calib, device, batch=512):
    """prune_distill.importance's mean absolute activations (stream channels
    at each point, each block's middle channels, the policy head's hidden
    channels), for a policy head of any width."""
    n_blocks, width = len(model.blocks), model.channels
    stream = torch.zeros(n_blocks + 1, width, device=device)
    mid = torch.zeros(n_blocks, width, device=device)
    pol = torch.zeros(model.policy[0].out_channels, device=device)
    seen = 0
    for i in range(0, len(calib), batch):
        x, _, _, _ = to_device(calib[i:i + batch], device, SCALE)
        h = model.stem(x)
        stream[0] += h.abs().mean(dim=(2, 3)).sum(0)
        for b, block in enumerate(model.blocks):
            m = F.relu(block.bn1(block.conv1(h)))
            mid[b] += m.abs().mean(dim=(2, 3)).sum(0)
            h = F.relu(h + block.bn2(block.conv2(m)))
            stream[b + 1] += h.abs().mean(dim=(2, 3)).sum(0)
        hidden = model.policy[2](model.policy[1](model.policy[0](h)))
        pol += hidden.abs().mean(dim=(2, 3)).sum(0)
        seen += len(x)
    return stream / seen, mid / seen, pol / seen


@torch.no_grad()
def evaluate(model, val, device, gates=(None, None, None), batch=1024):
    correct = seen_valid = 0
    error = 0.0
    for i in range(0, len(val), batch):
        x, target, value, valid = to_device(val[i:i + batch], device, SCALE)
        policy, v = gated_forward(model, x, *gates)
        correct += ((policy.argmax(1) == target) & valid).sum().item()
        seen_valid += valid.sum().item()
        error += (v.float() - value).abs().sum().item()
    return correct / max(seen_valid, 1), error / len(val)


@torch.no_grad()
def recalibrate(model, calib, device, gates=(None, None, None), batch=512):
    """Recompute every BatchNorm's statistics on the calibration positions."""
    bns = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None                     # a plain average over all batches
    model.train()
    for i in range(0, len(calib), batch):
        x, _, _, _ = to_device(calib[i:i + batch], device, SCALE)
        gated_forward(model, x, *gates)
    model.eval()
    for m in bns:
        m.momentum = 0.1


def lowest(score, frac):
    """Boolean mask, True for the lowest `frac` of score."""
    flat = score.flatten()
    k = int(round(frac * flat.numel()))
    mask = torch.zeros_like(flat, dtype=torch.bool)
    if k:
        mask[torch.argsort(flat)[:k]] = True
    return mask.view_as(score)


def main():
    ckpt = arg("--ckpt")
    if not ckpt:
        print(__doc__)
        sys.exit(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_calib = arg("--calib", 8192, int)
    n_eval = arg("--eval", 20480, int)
    seeds = arg("--seeds", 3, int)
    out_json = arg("--json", ckpt.replace(".pt", "_obd.json"))

    model = load_teacher(ckpt, device)
    if model.wdl or model.dual:
        sys.exit("WDL nets are not handled here")
    original = {k: v.clone() for k, v in model.state_dict().items()}

    data = np.memmap(arg("--data"), dtype=EVAL_RECORD, mode="r")
    rng = np.random.default_rng(0)
    # Calibration from the training part only: the file's last 200k is the
    # held-out yardstick, scored from --val.
    idx = np.sort(rng.choice(len(data) - 200_000, n_calib, replace=False))
    calib = np.array(data[idx])
    val = np.array(np.memmap(arg("--val"), dtype=EVAL_RECORD, mode="r")[:n_eval])
    total_w = sum(p.numel() for _, p in prunable(model))
    print(f"obd: {ckpt}, {len(model.blocks)} blocks x {model.channels}, "
          f"{total_w / 1e6:.2f}M prunable weights | calibration {n_calib:,} "
          f"(per-position Fisher) | evaluation {n_eval:,} held out | {device}", flush=True)

    # The gated forward with all gates open must be the net itself.
    with torch.no_grad():
        x, _, _, _ = to_device(val[:256], device, SCALE)
        p0, v0 = model(x)
        p1, v1 = gated_forward(model, x, torch.ones(model.channels, device=device),
                               torch.ones(len(model.blocks), model.channels, device=device),
                               torch.ones(model.policy[0].out_channels, device=device))
        gap = max(float((p0 - p1).abs().max()), float((v0 - v1).abs().max()))
    print(f"gated forward vs the net: max difference {gap:.2e}", flush=True)
    if gap > 1e-4:
        sys.exit("gated forward does not reproduce the net")

    base = evaluate(model, val, device)
    print(f"unpruned: top move {base[0]:.1%}, value error {base[1]:.4f}\n", flush=True)
    results = {"ckpt": ckpt, "base": base, "weights": [], "channels": []}

    t0 = time.time()
    w_sal, w_fisher, s_stream, s_mid, s_pol = saliencies(model, calib, device)
    print(f"saliencies done ({time.time() - t0:.0f}s)\n", flush=True)
    weights = prunable(model)

    def restore():
        model.load_state_dict(original)

    def run(label, apply, gates=(None, None, None)):
        restore()
        apply()
        raw = evaluate(model, val, device, gates)
        recalibrate(model, calib, device, gates)
        rec = evaluate(model, val, device, gates)
        restore()
        return raw, rec

    # ------------------------------------------------ weight by weight
    # Global: one ranking over the whole net, as in the paper, so OBD also
    # decides how much each layer loses. Per layer: the same fraction from
    # every layer, ranked within it, which isolates the choice of weights.
    print("== weights (top move / value error, raw -> after BN recalibration)")
    flat_obd = torch.cat([s.flatten() for s in w_sal])
    flat_mag = torch.cat([p.detach().flatten() ** 2 for _, p in weights])
    sizes = [p.numel() for _, p in weights]
    w_methods = ("obd", "magnitude", "obd-layer", "magnitude-layer", "random")
    for frac in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95):
        row = {"frac": frac}
        for method in w_methods:
            trials = range(seeds) if method == "random" else range(1)
            outs = []
            for t in trials:
                if method == "random":
                    gen = torch.Generator(device="cpu").manual_seed(t)
                    score = torch.rand(sum(sizes), generator=gen).to(device)
                    cut = lowest(score, frac)
                elif method.endswith("-layer"):
                    flat = flat_obd if method.startswith("obd") else flat_mag
                    cut = torch.cat([lowest(s, frac) for s in torch.split(flat, sizes)])
                else:
                    cut = lowest(flat_obd if method == "obd" else flat_mag, frac)
                parts = torch.split(cut, sizes)

                def apply(parts=parts):
                    with torch.no_grad():
                        for (_, p), c in zip(prunable(model), parts):
                            p.masked_fill_(c.view_as(p), 0.0)
                outs.append(run(method, apply))
            raw = np.mean([o[0] for o in outs], axis=0)
            rec = np.mean([o[1] for o in outs], axis=0)
            row[method] = {"raw": raw.tolist(), "recal": rec.tolist()}
        results["weights"].append(row)
        print(f"  {frac:4.0%} zeroed | " + " | ".join(
            f"{m} {row[m]['raw'][0]:5.1%} {row[m]['raw'][1]:.3f} -> "
            f"{row[m]['recal'][0]:5.1%} {row[m]['recal'][1]:.3f}"
            for m in w_methods), flush=True)

    # Where OBD puts its cuts: the share of each layer zeroed at 70%.
    cut = torch.split(lowest(flat_obd, 0.7), sizes)
    print("  OBD at 70%, share of each layer zeroed:", flush=True)
    for (name, p), c in zip(weights, cut):
        print(f"    {name:28s} {p.numel():>9,} weights  {c.float().mean():6.1%}")
    results["obd70_by_layer"] = {n: float(c.float().mean()) for (n, _), c in zip(weights, cut)}

    # ------------------------------------------------ whole channels
    print("\n== channels (top move / value error, raw -> after BN recalibration)")
    stream_act, mid_act, policy_act = activations(model, calib, device)
    n_blocks = len(model.blocks)
    readers_stream = [weight_norm_in(model.blocks[l].conv1) for l in range(n_blocks)] + \
        [weight_norm_in(model.policy[0]) + weight_norm_in(model.value_conv[0])]
    wanda_stream = sum(stream_act[l] * readers_stream[l] for l in range(n_blocks + 1))
    mag_stream = sum(readers_stream)
    wanda_mid = torch.stack([mid_act[b] * weight_norm_in(model.blocks[b].conv2)
                             for b in range(n_blocks)])
    mag_mid = torch.stack([weight_norm_in(model.blocks[b].conv2) for b in range(n_blocks)])
    wanda_pol = policy_act * weight_norm_in(model.policy[3])
    mag_pol = weight_norm_in(model.policy[3])

    kinds = {
        "stream": (s_stream, wanda_stream, mag_stream, (0.25, 0.5)),
        "mid": (s_mid, wanda_mid, mag_mid, (0.25, 0.5, 0.75)),
        "policy": (s_pol, wanda_pol, mag_pol, (0.5, 0.75, 0.9)),
    }
    for kind, (obd_s, wanda_s, mag_s, fracs) in kinds.items():
        for frac in fracs:
            row = {"kind": kind, "frac": frac}
            for method in ("obd", "wanda", "magnitude", "random"):
                trials = range(seeds) if method == "random" else range(1)
                outs = []
                for t in trials:
                    if method == "random":
                        gen = torch.Generator(device="cpu").manual_seed(100 + t)
                        score = torch.rand(obd_s.shape, generator=gen).to(device)
                    else:
                        score = {"obd": obd_s, "wanda": wanda_s, "magnitude": mag_s}[method]
                    if kind == "mid":       # the same fraction in every block
                        cut = torch.stack([lowest(score[b], frac) for b in range(n_blocks)])
                    else:
                        cut = lowest(score, frac)
                    g = (~cut).float()
                    gates = {"stream": (g, None, None), "mid": (None, g, None),
                             "policy": (None, None, g)}[kind]
                    outs.append(run(method, lambda: None, gates))
                raw = np.mean([o[0] for o in outs], axis=0)
                rec = np.mean([o[1] for o in outs], axis=0)
                row[method] = {"raw": raw.tolist(), "recal": rec.tolist()}
            results["channels"].append(row)
            print(f"  {kind:6s} {frac:4.0%} cut | " + " | ".join(
                f"{m} {row[m]['raw'][0]:5.1%} {row[m]['raw'][1]:.3f} -> "
                f"{row[m]['recal'][0]:5.1%} {row[m]['recal'][1]:.3f}"
                for m in ("obd", "wanda", "magnitude", "random")), flush=True)

    json.dump(results, open(out_json, "w"), indent=1)
    print(f"\nwrote {out_json}")


if __name__ == "__main__":
    main()
