"""
bench_train.py - where does train_v2.py's time go?

Times the pieces of one training step separately, then the variants that
might make it faster, all on the same net and batch size:

    data   reading a batch of records off disk, expanding it to planes
    gpu    the training step alone, on a batch already on the GPU
    full   train_v2.py's loop as it is: data, then step, one after the other

and for the step itself: without the per-step .item() syncs, channels-last
memory layout, torch.compile, both, a bigger batch, and the data loading
moved onto a background thread so it overlaps the GPU.

Usage (on a GPU node):
    python bench_train.py --data data/evals_new.bin [--blocks 12] [--channels 256]
        [--batch 512] [--steps 150]
"""

import queue
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from train_v2 import EVAL_RECORD, ChessNetV2, amp_dtype, arg, expand, to_device

device = torch.device("cuda")
data_path = arg("--data", "data/evals_new.bin")
blocks = arg("--blocks", 12, int)
channels = arg("--channels", 256, int)
batch = arg("--batch", 512, int)
steps = arg("--steps", 150, int)
WARMUP = 20
dtype = amp_dtype()
scale = 400.0

data = np.memmap(data_path, dtype=EVAL_RECORD, mode="r")
rng = np.random.default_rng(0)
print(f"bench_train: {blocks}x{channels}, batch {batch}, {steps} timed steps each, "
      f"{dtype}, torch {torch.__version__}, {torch.cuda.get_device_name()}\n"
      f"data {data_path}: {len(data):,} records", flush=True)


def read(n=batch):
    return np.asarray(data[np.sort(rng.integers(0, len(data), n))])


def report(name, seconds, n, base=None):
    rate = n * batch / seconds if base is None else n * base / seconds
    print(f"  {name:<44} {1000 * seconds / n:7.2f} ms/step  {rate:>9,.0f} pos/s", flush=True)
    return rate


# ------------------------------------------------------------ data side
print("\ndata, per batch (CPU):")
for _ in range(5):
    read()
t = time.perf_counter()
for _ in range(steps):
    recs = read()
report("read records (random rows of the memmap)", time.perf_counter() - t, steps)
t = time.perf_counter()
for _ in range(steps):
    expand(recs, scale)
report("expand to planes and targets", time.perf_counter() - t, steps)
t = time.perf_counter()
for _ in range(steps):
    x = to_device(read(), device, scale)
torch.cuda.synchronize()
report("read + expand + copy to GPU", time.perf_counter() - t, steps)


# ------------------------------------------------------------ GPU side
def make(channels_last=False, compiled=False):
    model = ChessNetV2(blocks, channels).to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    net = torch.compile(model) if compiled else model
    return model, net, opt


def step(model, net, opt, batch_gpu, sync=True, channels_last=False):
    x, target, value, valid = batch_gpu
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    with torch.autocast("cuda", dtype=dtype):
        policy, predicted = net(x)
        policy_loss = F.cross_entropy(policy[valid], target[valid])
        value_loss = F.mse_loss(predicted.float(), value)
        loss = policy_loss + value_loss
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if sync:      # train_v2.py reads both losses back every step
        policy_loss.item()
        value_loss.item()


def time_gpu(name, channels_last=False, compiled=False, sync=True, n_batch=batch):
    try:
        model, net, opt = make(channels_last, compiled)
        b = to_device(read(n_batch), device, scale)
        for _ in range(WARMUP if not compiled else 40):
            step(model, net, opt, b, sync, channels_last)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(steps):
            step(model, net, opt, b, sync, channels_last)
        torch.cuda.synchronize()
        return report(name, time.perf_counter() - t, steps, base=n_batch)
    except Exception as e:          # a variant failing should not end the run
        print(f"  {name:<44} failed: {type(e).__name__}: {str(e).splitlines()[0][:100]}", flush=True)
        return None


print("\ntraining step alone (batch already on the GPU):")
gpu_plain = time_gpu("as train_v2.py does it")
time_gpu("without the per-step .item() syncs", sync=False)
time_gpu("channels-last", channels_last=True)
time_gpu("torch.compile", compiled=True)
time_gpu("channels-last + torch.compile", channels_last=True, compiled=True)
time_gpu(f"batch {2 * batch}", n_batch=2 * batch)
time_gpu(f"batch {2 * batch}, channels-last + compile", channels_last=True, compiled=True,
         n_batch=2 * batch)


# ------------------------------------------------------------ whole loop
def full(prefetch):
    model, net, opt = make()
    q = queue.Queue(maxsize=4)
    stop = threading.Event()

    def producer():
        while not stop.is_set():
            # pinned memory lets the copy to the GPU run asynchronously
            x, target, value, valid = expand(read(), scale)
            q.put(tuple(torch.from_numpy(a).pin_memory() for a in (x, target, value, valid)))

    if prefetch:
        threads = [threading.Thread(target=producer, daemon=True) for _ in range(2)]
        for th in threads:
            th.start()

    def next_batch():
        if prefetch:
            return tuple(a.to(device, non_blocking=True) for a in q.get())
        return to_device(read(), device, scale)

    for _ in range(WARMUP):
        step(model, net, opt, next_batch())
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(steps):
        step(model, net, opt, next_batch())
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t
    stop.set()
    return elapsed


print("\nwhole loop, real data each step:")
full_rate = report("as train_v2.py does it (data, then step)", full(False), steps)
report("data on 2 background threads, overlapping", full(True), steps)
if gpu_plain:
    print(f"\nthe loop runs at {full_rate / gpu_plain:.0%} of the step-alone speed "
          f"({gpu_plain - full_rate:,.0f} pos/s lost to waiting on data)")
