"""
fit_gap.py - is a net overfitting or undertrained? Scores it with one measure
on positions it trained on and on the held-out validation tail.

    held-out       the last 200k records of the last --data file, which
                   train_v2.py holds out as validation (never trained on)
    train, near    the 200k training records just before that tail: the same
                   stretch of the database, so any gap is memorisation rather
                   than a difference between parts of the data
    train, random  200k records drawn from all the training data

Training seen positions much better than held-out ones -> memorising, more
passes over this data will stop helping. About equal -> the net is not yet
fitting even what it has seen: more training or a bigger net still pays.

Usage (GPU node):
    python fit_gap.py --data data/evals_new.bin,data/evals_d22.bin \
        --ckpts checkpoints/lich12_best.pt,checkpoints/mix_best.pt [--n 200000]
"""

import numpy as np
import torch
import torch.nn.functional as F

from train_v2 import EVAL_RECORD, ChessNetV2, arg, head_sizes, to_device

VAL_TAIL = 200_000

device = torch.device("cuda")
paths = arg("--data").split(",")
ckpts = arg("--ckpts").split(",")
n = arg("--n", 200_000, int)
batch = 1024
scale = 400.0

files = [np.memmap(p, dtype=EVAL_RECORD, mode="r") for p in paths]
last = files[-1]
sets = {"held-out": np.asarray(last[len(last) - VAL_TAIL:][:n]),
        "train, near": np.asarray(last[len(last) - VAL_TAIL - n:len(last) - VAL_TAIL])}
sizes = [len(f) - (VAL_TAIL if i == len(files) - 1 else 0) for i, f in enumerate(files)]
rng = np.random.default_rng(0)
which = rng.choice(len(files), size=n, p=np.array(sizes) / sum(sizes))
parts = [np.asarray(f[np.sort(rng.integers(0, s, (which == i).sum()))])
         for i, (f, s) in enumerate(zip(files, sizes))]
sets["train, random"] = np.concatenate(parts)
print(f"fit_gap: {n:,} positions a set, training data {', '.join(paths)}", flush=True)


@torch.no_grad()
def score(model, recs):
    mae = mse = ce = 0.0
    correct = valid_n = 0
    for i in range(0, len(recs), batch):
        x, target, value, valid = to_device(recs[i:i + batch], device, scale)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            policy, predicted = model(x)
        predicted, policy = predicted.float(), policy.float()
        mae += (predicted - value).abs().sum().item()
        mse += ((predicted - value) ** 2).sum().item()
        ce += F.cross_entropy(policy[valid], target[valid], reduction="sum").item()
        correct += ((policy.argmax(1) == target) & valid).sum().item()
        valid_n += valid.sum().item()
    return mae / len(recs), mse / len(recs), ce / valid_n, correct / valid_n


for path in ckpts:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = ChessNetV2(ck["blocks"], ck["channels"], **head_sizes(ck["model"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"\n{path}  ({ck['blocks']}x{ck['channels']}, step {ck['step']:,})")
    print(f"  {'':<14} {'value error':>11} {'value MSE':>10} {'policy loss':>11} {'move match':>10}")
    res = {}
    for name, recs in sets.items():
        res[name] = score(model, recs)
        mae, mse, ce, acc = res[name]
        print(f"  {name:<14} {mae:11.4f} {mse:10.5f} {ce:11.4f} {acc:10.2%}", flush=True)
    h, t = res["held-out"], res["train, near"]
    print(f"  gap (held-out minus train, near): value error {h[0] - t[0]:+.4f} "
          f"({(h[0] - t[0]) / h[0]:+.1%}), policy loss {h[2] - t[2]:+.4f}, "
          f"move match {h[3] - t[3]:+.2%}")
