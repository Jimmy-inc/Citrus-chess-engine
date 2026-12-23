# chessbot

A chess engine built from scratch: a convolutional network with policy and
value heads, driven by batched MCTS, trained by supervision rather than
self-play. It plays on Lichess as **Jimmy_inc3710**.

I am learning this as I go. Explain reasoning rather than just handing me
commands, and tell me when something I am about to do is a bad idea.

---

## Where things stand

Two networks exist, in two different encodings. **They are not
interchangeable** — the v1 scripts cannot load a v2 checkpoint and vice
versa. Everything current is v2.

| checkpoint | encoding | what it is |
|---|---|---|
| `checkpoints/mix_best.pt` | v2 | **current best, the v2 that ships.** v2_best fine-tuned on self-play weakness data |
| `checkpoints/lc0_best.pt` | v2 | v2_best fine-tuned on Leela data — measured weaker |
| `checkpoints/v2_best.pt` | v2 | 12×256 trained on 200M Stockfish evals, 7.2 epochs |
| `checkpoints/evalfull_best.pt` | v1 | the old 6×128 net, still what Lichess runs |

**Strength, measured rather than guessed:**

- The old v1 net scored **+17 Elo (95% CI −8 to +42)** over 462 games
  against Stockfish 18 capped at 325 nodes, 400 sims a side. This is the
  baseline every later comparison should use.
- v2 (step 1.26M, 20k sims) **drew full-strength Stockfish 18 at 8M nodes**
  by threefold repetition, having held +1 to +2.5 through the middlegame.
- lc0_best **drew two games against Stockfish 18 at 4.5M nodes**, 10k sims,
  from the standard opening. Note these were deterministic, so it is one
  game as each colour rather than a sample.

- **mix_best beats v2_best by +62 Elo (±21)**, from ~1,100 games each
  against Stockfish 19 at 1,500 nodes, 400 sims, `--seed 1` (Sep 30):
  mix_best 52.6% (+18 Elo vs SF), v2_best 43.7% (−44). mix_best is v2_best
  fine-tuned 2 epochs on 25% self-play weakness positions + 75% rehearsal.

- **First-play urgency 0.3 is worse: −49 Elo (−77 to −21)** against FPU
  off, 343 games of mix_best against itself with `versus.py`, 800 sims,
  seed 1 (Oct 2). FPU stays off (`search_v2.FPU_REDUCTION = None`).

- **The castling fix did not show a gain against Stockfish:** mix_best
  scored 49.9% with it against long_mix2's 52.6% over the same 1,114
  seed-1 openings (−19 Elo, ±21, so not conclusive either way; Oct 2).
  The two runs also differ in code version (BN folding, cache), so later
  games are not perfectly paired. The direct `versus.py` test then
  settled it: **neutral**, −3 Elo (−21 to +15) over 642 games at 400 sims
  (Oct 4). The fix stays, as the lookup that matches training.

- **cpuct tuned to 2.5** (Oct 4, `versus.py`, mix_best, each against 2.0,
  seeds 1 and 2 pooled): at 800 sims 1.0 −102, 1.5 −45, **2.5 +14 (+1 to
  +28)**, 3.0 +9, 4.0 −5; at 1,600 sims 2.5 +3 and 3.0 −6, both within
  noise. The curve is flat between 2.0 and 3.0, and the setting matters
  less as search grows, so expect only a few Elo at Lichess sim counts.
  **Re-tuned for l12wk_cos on the C++ engine** (Nov 2, `uci_match.py`,
  each against 2.5, 1,000 games over seeds 1 and 2): at 800 sims 1.5 −36,
  2.0 −15, 3.0 −8 (−20 to +4), 3.5 −22, 4.0 −19; at 1,600 sims 3.0 −19
  (−31 to −7). 2.5 stays.

- **A preview fine-tune on mined mistakes made the net weaker** (Oct 4).
  `hardprev`: mix_best + 4,000 steps at lr 1e-4 on a mix of 66k
  `mine_hard.py` mistakes (>20cp) at 10% with rehearsal. Head to head
  against mix_best: 44.1%, −41 Elo (−77 to −6) after 204 games. Against
  Stockfish 1,500 nodes: 39.9% after 169 games, where mix_best with the
  same settings scored 49.9%. Cause not yet known.

- **CCRL-anchored gauntlet: ~3,483 on the CCRL 40/15 scale (95% 3,460 to
  3,508)** (Nov 6-7, `uci_match.py`, l12wk_cos_final on the C++ engine, one
  cluster A4000, against six engines on 4 threads / 256 MB, 20 s a move each,
  30 games apiece over the same 15 seed-1 openings): Laser 1.7 (3337) 68%,
  Xiphos 0.6 (3385) 65%, Stockfish 8 (3436) 53%, Ethereal 12.75 (3453) 57%,
  Stockfish 9 (3489) 50%, Stockfish 10 (3520) 45%; performance 3,459-3,500
  against each. As White 73%, as Black 39%. Fitted over 90 colour-swapped
  pairs, anchors from the Nov 2026 list. About 113th of ~900 engine families,
  but with a GPU CCRL would not give it. All 48 threefold draws were ended by
  the harness on a *claimable* repetition (`is_game_over(claim_draw=True)`),
  8 of them with Citrus clearly winning by both engines' evals, so the true
  figure is if anything a little higher. Earlier: 51.3% against Stockfish 8
  at 30 s a move (40 games, Nov 5-6). PGNs in `data/gauntlet/`.

- **The transformer beats the CNN: cf6m_swa +92 Elo over l12wk_cos at 0.5 s
  a move** (Nov 24, `cf_vs_l12wk_match.sh`, jobs 4087-4090, each net in its
  bot setup: cf6m_swa_fused.ts with CUDA graphs vs l12wk_cos on v2cpp_bot,
  one torch lane each): **+118 =79 −53 over 250 games, 63.0%**; the four
  shards +83, +110, +64, +118, each 95% interval above zero (lowest bound
  +19). Stopped there by Jimmy as clear. PGNs `data/cf_vs_l12wk_05s_s1-4.pgn`.
  **cpuct tune for it started the same day** (`cf_cpuct.sh C SEED 126`, jobs
  4091-4100, coral09-13): the bot setup at C ∈ {1.5, 2.0, 3.0, 3.5, 4.0}
  against 2.5, 0.5 s a move (~10k nodes, against the 800/1,600-node tunes of
  Oct and Nov), 2 seeds × 126 games each, logs `logs/cf_cpuct_C_sS.out`.
  Progress: `ssh teach chessbot/cpuct_status.sh` (no `~/`: the Mac's shell
  would expand it). At ~60 games a value, 4.0 was −64 (−129 to −3), so on
  Jimmy's word its two jobs were stopped (66 games kept in the logs) and the
  GPUs given to the leaders: seed-3 shards for 1.5 and 2.0 (jobs 4133-4134).
  **Final (Nov 24, ~7 pm), each against 2.5: 1.5 +8 (−17 to +34, 378 games),
  2.0 +9 (−17 to +35, 378), 3.0 −17 (−48 to +14, 252), 3.5 −44 (−76 to −14,
  252), 4.0 −64 (−129 to −3, 66).** Flat from 1.5 to 2.5, falling above it:
  a sharper policy wants less exploration than the CNNs (which also peaked at
  2.5, falling below it). 2.5 kept, no change shown.

**Bot filters, Nov 24, ~9:15 pm** (Jimmy): rapid only and 2500+. In
`~/lichess-bot/config.yml` (backup `config.yml.bak-2026-11-24b`):
`challenge: time_controls: [rapid]` (was rapid, classical) and `min_rating:
2500` (checked against the challenger's rating in that speed,
`lib/model.py` `is_supported_rating`; unrated challengers pass);
`matchmaking: opponent_min_rating: 2500` (was 2300),
`challenge_initial_time: [480 … 900]` (was 180 … 900) and
`challenge_increment: [1 … 10]` (was 1 … 30): matchmaking draws base and
increment independently (`lib/matchmaking.py`), so every pair must be rapid,
base + 40 × inc from 520 to 1,300 s (Lichess rapid is 480-1,499). Restarted to
take effect: new job 4158 queued `--dependency=afterany:4082`, old job ended
by `bot_stop.sh 4082 23:59` (watcher 4159) between games at 9:18 pm; 4158
then waited on `(Priority)` behind other users' jobs, the cluster being full,
log `~/lichess-bot/logs/bot_cf6m_swa_graph_rapid.out`.

**The known weakness, seen repeatedly: conversion.** The net reaches
winning positions and fails to finish them, usually shuffling into a
repetition. Traced once with `analyse.py` to the value head misjudging
resulting positions, not to the search failing to find moves. Rook and
minor-piece endgames are the worst case.

---

## Repository

Public on GitHub as **Citrus**: https://github.com/Jimmy-inc/Citrus-chess-engine
(this folder is the git repo, `main` branch). Code and docs only:
`.gitignore` keeps out data, checkpoints, tablebases, PGNs, logs and old
backup folders. Commits use the GitHub noreply email, set for this repo
only. A local clean filter (`.gitattributes`, `filter.private` in
`.git/config`) writes the cluster login as `UTORID` and the university
email as `EMAIL` in the published copies of the notes, scripts and source
files (since Dec 19; before, only this file); the local copies keep the
real ones. A fresh clone lacks the filter, so set it again before
committing from there.

---

## Two machines

**MacBook Pro M4 Pro, 24GB** — `~/Desktop/chessbot`, venv at `.venv`.
Runs on MPS at roughly 2,700 sims/s with the v2 net since the Sep 29
search optimisations (1,700 before). This is where games,
matches and Lichess play happen.

**teach.cs cluster** — `ssh UTORID@teach.cs.utoronto.ca`, project at
`~/chessbot`, venv at `.venv`. All training happens here.

- `wolf` is the login host: 48 cores, 1TB RAM, **no GPU**. Never train on it.
- `sinfo` shows partition `general` with six **coral** nodes, two RTX A4000
  (16GB) each.
- Home directory is shared across the cluster, so a venv made on wolf works
  on the compute nodes.
- Quota is ~48GB. It fills up fast; `./status.sh` reports it.
- No per-user GPU limit is enforced: five jobs ran at once on Oct 2. Be
  considerate anyway in term time.
- **Pass `--mem` on every job.** The default is half a node's memory
  (47GB of 95GB), so any two jobs fill a node however many cores are free.
  Found Oct 6 when labelling shards sat on `(Resources)` beside two GPU
  jobs. `--mem=8G` is plenty for self-play, matches and a 6-worker
  labelling shard; training wants more (try 32G).

Jobs are submitted with `sbatch`, never `srun`, for anything long — `srun`
dies when the SSH connection drops. Always set `--time`; the partition has
no limit, so a forgotten job holds a GPU indefinitely. Check `squeue`
without a user filter before taking several nodes: it is term time and
classes have priority.

```bash
# a GPU training job
sbatch -p general --gres gpu --mem=32G --time=48:00:00 -o ~/chessbot/logs/NAME.out \
  --wrap "cd ~/chessbot && ./.venv/bin/python -u SCRIPT.py ARGS"

# CPU only
sbatch -p general --mem=8G --time=24:00:00 -o ~/chessbot/logs/NAME.out --wrap "..."

squeue -u UTORID
scancel JOBID
./status.sh          # jobs, disk, data, training, all at once
```

---

## The v2 encoding

`encoding_v2.py` defines it, and has a self-test: `python encoding_v2.py`
should print 11/11.

**Canonical orientation.** The board is flipped and colours swapped when
Black is to move, so the network always sees "me at the bottom". This
halves what it has to learn and removes the need for a side-to-move plane.
17 planes: 12 piece, 4 castling, 1 en passant.

**Convolutional policy, AlphaZero scheme.** 4,672 outputs = 64 origin
squares × 73 move types (56 queen-like: 8 directions × 7 distances; 8
knight; 9 underpromotions). Queen promotions reuse the plain move plane.
`MOVE_LOOKUP[from, to, promo]` gives the index.

This replaced a dense 4,096-way layer that held **8.4M of the old net's
10.3M parameters**. The current 12×256 net has 15.0M parameters with 14.2M
in the trunk and 0.6M in the policy head — which matches how Lc0 and
AlphaZero distribute theirs.

---

## Files

**Core v2 — the current pipeline**

- `encoding_v2.py` — canonical planes, move indexing, self-test
- `train_v2.py` — `ChessNetV2`, trains on Stockfish eval records
- `search_v2.py` — batched MCTS. Also `python search_v2.py` to play it
- `match_v2.py` — plays Stockfish, reports Elo with a confidence interval
- `versus.py` — two versions of the bot head to head: same net with different
  search settings (`--a "fpu=0.3" --b ""`), or two nets. For tuning
  search settings; confirm the winner against Stockfish afterwards
- `uci_v2.py` + `run_engine_v2.sh` — UCI wrapper for lichess-bot
- `convert_lc0.py` — Leela chunks → training records. **Has a self-test**
- `train_lc0.py` — trains against Leela's visit distributions
- `fetch_lc0.py` — download, convert, delete loop within a disk budget
- `status.sh` — one-command progress check
- `ddp_train.sh` — `train_v2.py` on 2 GPUs under Slurm (Oct 17), one
  process per GPU with gradients averaged each step (PyTorch DDP).
  Measured on mix_best's net: **9,800 positions/s on 2 GPUs against 5,400
  on one (1.81x)**. Two is the ceiling: the `general` partition has
  `MaxNodes=1` and each coral node has two A4000s. Give the job its GPUs
  with `--gres=gpu:2`, not `--gpus-per-task` (NCCL then fails with "invalid
  device ordinal"). `--batch` is per GPU, so 2 GPUs train on 1,024
  positions a step. Same day `train_v2.py` gained `--warmup`,
  `--shrink-perturb LAMBDA,NOISE` (Ash & Adams 2020) and `--extra FILE
  --extra-frac F` (each batch draws a share from a second file, e.g.
  weakness positions, with fresh rehearsal from `--data`).
- `multinode/` — **two nodes, 4 GPUs: measured feasible** (Nov 20). Slurm
  rejects `-N 2` (MaxNodes=1), so `probe.sh` / `probe2.sh ROLE RUN` run as two
  single-node jobs that meet through `multinode/rdv/RUN/` (each gives up after
  35 min alone). Nodes reach each other on high ports over `eth0`: 10 GbE, no
  InfiniBand, 8.3-8.4 Gbit/s TCP each way, 87 µs round trip (`netprobe.py`).
  NCCL all_reduce of 64 MB: 12 ms on one node (PCIe), 58 ms across two.
  `ddp_bench.py` (12×256, lich12 heads, 16.3M params, bf16 autocast, no
  compile), positions/s: 1 GPU 6,208; 2 GPUs one node 11,313 (batch 512),
  12,116 (1,024); 4 GPUs two nodes 15,057 (512, fp32 gradients: +46 ms a step),
  19,903 (512, bf16 gradient hook), 20,819 (1,024), **22,768 (1,024 + bf16 hook,
  3.67× one GPU, 1.88× the best single node)**. Not wired into `ddp_train.sh`
  yet. Before real use: MaxNodes=1 is the admins' choice and this takes 4 of
  the partition's 12 GPUs, so ask them first; batch 1,024 per GPU is 4,096 a
  step (retune lr); a dead half leaves the other hanging until NCCL times out.
- **Gumbel AlphaZero loop** (Nov 20; Danihelka et al., ICLR 2022): continuous
  self-improvement of l12wk_cos on fresh BT4-stream positions. `v2cpp glabel`
  (built in `v2cpp_gl/` on the cluster; the bot's `v2cpp_bot/` untouched):
  Gumbel-top-16 + Sequential Halving at the root (mctx's visit table, c_visit 50,
  c_scale 1, values mapped to [0,1]), PUCT below, 32 sims; target policy
  π' = softmax(logits + σ(completedQ)), **value = Σ π'·completedQ**. Not the mean
  of the backups: Sequential Halving's forced visits to 16 candidates made that
  0.21 below the net's own value (lower in 91% of positions, error vs Stockfish
  0.233) and a learner on it doubled its yardstick value error (0.121 → 0.245);
  with Σ π'·Q the shift is +0.04 and the error stays ~0.134 (Nov 20 smoke tests,
  `loop/smoke*.sh`). Mac check, 1,970 Lichess positions, top move = Stockfish
  d22: raw policy 54.5%, Gumbel-32 π' 57.6%, PUCT-800 62.2% (115 vs 6.5
  positions/s): ~40% of the 800-sim gain for 1/25 of the sims. A4000: ~460
  positions/s per GPU (512 or 1,024 trees). `train_gumbel.py` learns (soft π',
  value MSE, BN frozen, lr 1e-4 warmup 2k, window 8M, max reuse 8), publishes
  `loop/current.ts` every 5,000 steps (actors reload within a minute), snapshots
  `loop/nets/gl_stepN.pt` every 100k, reports held-out KL and the Lichess
  yardstick each publish. `loop/controller.py` (job `gl_controller`, polls every 30 s) keeps the
  learner up, fills free GPUs with actors (`loop/actor.sh SLOT`, 1 GPU, 2 cores,
  8 GB, 6 h; source files split 12 ways; an actor uses ~1 core), leaves 2 GPUs
  free (a whole idle node via `--exclude`) only while another user has jobs on
  the cluster and uses all 12 (11 actors + learner) when it is ours alone, and
  whenever anyone else's job is pending cancels one actor per poll from the node
  where we hold the most GPUs. With 11 actors (~5,000 labels/s) the 1-GPU learner
  (~5,600 samples/s) is the bottleneck: each label is used about once. Every 3 h it
  runs `loop/eval.sh` (snapshot vs l12wk_cos, 200 games at 800 nodes) into
  `loop/evals.txt`. Stop it all: `echo stop > ~/chessbot/loop/STOP`
  ("keep-learner" in the file spares the learner). Logs `loop/logs/`. Slurm here
  does not list GPUs in a node's AllocTRES: read `sinfo -O GresUsed`.
  **Result: it made the net weaker, fast, and was stopped (Jimmy, Nov 20-21).**
  Run 1 (replay window 8M, max reuse 8): step 100,000 vs l12wk_cos, 200 games
  at 800 nodes, **−125 (−158 to −94)**. Jimmy's hypothesis was overfitting from
  reuse, so run 2 restarted from l12wk_cos with `--single-pass` (every label
  once, then deleted; the learner waits for actors): step 300,000 **−221 (−270
  to −179)**, worse. Reuse was not the cause: in run 1 the held-out KL kept
  falling (0.359 → 0.294) and held-out value error held at ~0.064, so the net
  generalised to new labels; the targets themselves pulled it down. Suspects,
  untested: a policy target too sharp for PUCT at c_visit 50, the value learnt
  only from its own 32-sim search, 32 sims being a weak teacher. `loop/` on the
  cluster (both runs' logs, snapshots, labels) is on Jimmy's external SSD; the
  code is still on the Mac (`loop/`, `train_gumbel.py`, `v2cpp` `glabel`).
- `bench_train.py` — where a training step's time goes (Oct 28, one A4000,
  12×256, batch 512): reading and expanding records is **3 ms of a 95 ms
  step**; the GPU is the limit, so a C++ trainer or a prefetch thread gains
  nothing. What does help is `train_v2.py --channels-last --compile` (added
  the same day): **10.6 → 13.0 steps/s (+23%)** in a real run, +28% for
  24×256 in the benchmark; **12,100 positions/s on 2 GPUs** with
  `ddp_train.sh`. The first step spends a minute compiling. Checked
  against the plain code from the same start and batches: every weight
  within 0.1% after 30 steps (bf16 rounding), same validation after 2,000
  steps; checkpoints are saved contiguous, load in `search_v2`, and resume.
- **Head sizes** (Oct 28): `train_v2.py --policy-channels N --value-channels
  N --value-hidden N` for a net started from random weights. Defaults are
  every earlier net (policy = trunk width, value 8 channels → 256 hidden).
  768 / 16 / 256 on a 256-wide net is exactly 3× the policy head's
  parameters (1.83M) and 2× the value head's (267k). Sizes are not stored
  as separate fields: `train_v2.head_sizes(state_dict)` reads them off the
  weights' shapes, and every loader (`search_v2.load`, so also
  `export_torchscript`/`export_coreml`, plus `soup`, `value_probe`,
  `prune_distill`, `train_lc0`, `train_search`, `--init`/resume) uses it.
  The C++ engine loads TorchScript, which carries the shapes itself.
  `export_net.py` / `abengine` assume the default heads.
- **WDL value head** (Nov 2): `train_v2.py --wdl R` gives a fresh net three
  value outputs (win/draw/loss logits), trained by cross-entropy against
  (1 − R) × the WDL the eval implies + R × the game result (`.result`
  beside the records; fishtest has them, Lichess evals do not). The eval →
  WDL map is Stockfish's form, win = σ((cp − a)/b), loss = σ((−cp − a)/b),
  fitted by maximum likelihood at the start and stored in the checkpoint
  (`wdl_fit`). On fishtest: **a 97.4, b 18.5** — Stockfish's normalised
  eval (+1.00 ≈ 50% wins) is near-certain beyond ±2 pawns in these games,
  and 0.00 is ~99% drawn. `search_v2.load` sets `as_score`, so the net
  answers win − loss and both engines (and `export_torchscript`) run it
  unchanged. Validation adds the held-out results' log loss next to the
  eval's own WDL (0.277). Caveat: win − loss saturates past ~±3 pawns, so
  unlike tanh(cp/400) it cannot rank one winning position over another.
  First run: `wdl12`, job 1495, ft12's recipe (12×256 default heads,
  fishtest, 5e-4 cosine to 1e-5 over 1.29M steps × 1,024) with `--wdl 0.5`;
  ~11,700 pos/s, ~31 h. Compare with ft12. It died Nov 3, 8:55 am, at step
  406,000: an NCCL broadcast timed out after rank 0 stalled for 10 minutes
  just after a validation and save (cause unknown, perhaps NFS); resumed
  from `wdl12_latest.pt` as job 1530 with no loss.
  `--dual` (same day) keeps the tanh head and adds the WDL head beside it,
  sharing the value convolution; the search reads the tanh one. Tested,
  not yet used in a run. `--data X.ranges` ("path first end" lines) trains
  on stretches of files in place: `data/fishtest/janjul.ranges` is the 73
  tests from Jan 1 to Aug 1, 204.2M records on one eval scale.
  **Jan–Jul pair, Nov 3** (jobs 1528 `jj12`, 1529 `jj12w`, 2 GPUs each):
  fresh 12×256 with lich12's heads (768 / 16 / 256) and lich12's recipe
  (5e-4, warmup 2k, cosine to 1e-5 over 1.37M steps × 1,024, ~6.9 passes);
  `jj12w` swaps the tanh head for a WDL head of the same size (`--wdl 0.5`,
  fit a 98.0, b 16.9). ~11,000 pos/s, ~35 h. The pair isolates the head;
  jj12 vs lich12 is fishtest Jan–Jul against Lichess evals.
- `fit_gap.py` — overfitting or undertrained? Scores nets with one measure on
  the 200k held-out tail, the 200k training records just before it, and 200k
  random training records (Oct 29). Findings: every net trained on this data
  scores ~0.010 value error better on the seen "near" records than on the
  tail, and that gap is the same after <1 pass (lich12 at 250k), 2–4 passes
  (lich runs) and 7 (v2_best), so it is not growing memorisation. Nets that
  never saw the data (ft12, ft24) find the tail slightly *easier* (−0.004).
  Also: the training log's validation uses only the tail's first 10,240
  records, which are easier than the rest (lich12 0.108 there, 0.127 on all
  200k); rankings agree, absolute numbers do not.

**Weakness data** — what produced `mix_best.pt`

- `selfplay.py` — the net against itself, PGN with its evals
- `label_weak.py` — Stockfish flags blunders and misjudged positions
- `label_all.py` — the successor to `label_weak.py` (Oct 6). `label` runs
  Stockfish over every position once and keeps everything: best move and
  score, the played move scored by the same search at the same depth, the
  net's eval, mate distances. Resumable, writes as it goes. `select` applies
  a rule afterwards: the new one (played move over 20cp worse than best,
  uncapped; slower or lost forced mates as "conversion"; misjudged on the
  −1..+1 scale) or `--rule old`, which reproduces `label_weak.py` exactly
  (verified flag-for-flag). Its report gives blunders >50cp per 100 moves,
  the quality measure to compare across rounds. ~1.45× slower to label.
- `mine_hard.py` — weakness data from `evals_d22.bin` without self-play:
  `score` (value error and policy surprise for every record), `mistakes`
  (searches the most surprising positions; where the bot's move differs,
  Stockfish scores both), `select` (thresholds, writes the subset). Most
  disagreements with Stockfish are equally good moves, not mistakes — only
  count a position if Stockfish says the bot's move lost ground
- `mix_data.py` — blends weakness records with rehearsal data (25/75)
- `obd.py` — Optimal Brain Damage (LeCun et al. 1990), one-shot, no
  retraining (Nov 16, l10h5_best; `data/obd_l10h5_c{8192,32768}.json`).
  Curvature = per-position empirical Fisher (8,192 positions: 90 s on an
  A4000). Unpruned: 51.8% top move, value error 0.114 on 20,480 yardstick
  positions. **Weights: OBD fails, magnitude wins.** 30% zeroed: OBD 15%
  (global) / 24% (per layer) top move against magnitude per layer + BN
  recalibration 51.2%, 0.125; 50%: magnitude per layer 47.1%, 0.200. More
  calibration (32,768) did not rescue OBD, so not noise: its quadratic is
  local, removing whole large weights is not, and value loss is small next
  to policy cross-entropy, so it empties the value head (98.7% of value_fc.0
  at 70%). **Channels: OBD wins** (gate m per channel, saliency ½E[(dL/dm)²],
  Theis et al. 2018), after BN recalibration: 25% of the residual stream 41.4%
  (Wanda 34.1, random 26.9); 25% of every block's middle channels 44.3%, 0.187
  (Wanda 34.4, random 38.4); identical at 8,192 and 32,768. Policy-head hidden
  channels: no score beats random (50% cut at random 47.3%: the 1,280 are
  redundant before any retraining).
  **Healed, Nov 16** (`pd_heal.sh SHAPE START`, `prune_distill.py --score
  obd|wanda --mid N --policy-channels N --warmup N`; `train_v2` blocks may now
  have a narrower middle, read back by `head_sizes`): l10h5_best cut to m192
  (stream 256, middle 192, policy 640: 0.70x compute) and s192 (all 192, policy
  640: 0.53x), distilled from l10h5 for 200k steps × 512 on evals_d22 (pruned
  lr 2e-4, random 5e-4, cosine). Final on the 200k yardstick (teacher 53.2%,
  0.128): m192 OBD 52.3% / 0.133, Wanda 51.8 / 0.136, random 50.5 / 0.150;
  s192 OBD 51.5 / 0.139, Wanda 50.9 / 0.143, random 50.0 / 0.154. OBD > Wanda
  by ~0.5 points throughout; random closed from 4 points behind to 1.5-2 and
  was still gaining, so pruning saves training time more than it sets a
  ceiling. **But the cut nets lose at equal time** (1 s a move,
  `run_engine_v2cpp.sh`, 500 games each over seeds 1-2): m192 OBD vs l10h5
  46.2%, −26 (−51 to −2); s192 OBD 44.3%, −40 (−64 to −16). The speedup
  mostly vanishes on the cluster: 1.09-1.26x (m192) and 1.06-1.30x (s192) more
  nodes/s on the old build, 1.11-1.29x on the new code's `torch` backend,
  against 1.44x for m192 on the Mac's Neural Engine. On the A4000 the net is
  not the bottleneck at these batch sizes, so a cheaper net buys little search.
  Nets: `checkpoints/pd_{m192,s192}_{obd,wanda,rand}_final.pt` (.ts).
- `bench_search.py` — search speed, old code against new

**Compiled engines (Oct 16)**

- `v2cpp/` — **Citrus v2 in C++**, a line-for-line port of `search_v2.py` +
  `uci_v2.py` (batched PUCT, virtual loss, cache, draw rules, time
  management, pondering). The net runs through libtorch from the venv's
  PyTorch on MPS, so its outputs are bit-identical to Python's; the board
  (`v2cpp/board.h`) reproduces python-chess's move order, repetition and
  insufficient-material rules (checked on ~49k positions). `v2cpp_check.py`
  compares search trees: **identical root statistics on 30/30 positions**
  at 800 and 1,600 sims, fresh or shared cache. ~1.4-1.5x faster (about
  4,100-5,900 sims/s on the Mac); the network is 98% of its time, so that
  is the ceiling while staying identical. **Not ported: Syzygy probing**
  (differs in 5-or-fewer-piece positions), quiescence and material
  blending (off by default), the CUDA path. Needs `export_torchscript.py
  --ckpt checkpoints/X.pt` (writes `X.ts`); launcher `run_engine_v2cpp.sh`;
  build `make -C v2cpp`; play it with `v2cpp/v2cpp play`.
  **Neural Engine backend** (`--backend ane`, UCI option `Backend`):
  Core ML via `v2cpp/coreml_bridge.mm`, models from `export_coreml.py`
  (`X.coreml/b{1,8,16,32,48}.mlpackage`; one fixed batch size per model,
  because with a set of allowed sizes Core ML silently fell back to the CPU
  at ~1,200 positions/s). 16-bit, so close to but not identical with
  Python (values within ~0.004). Measured on 30 positions: **8,600-9,100
  sims/s against MPS's 3,600-4,100 (2.2-2.4x)**, same move chosen 30/30
  at 800 and at 3,000 sims, top-3 moves 99-100% shared. The default stays
  `mps`, the bit-identical one.
  **MCTS-solver** (Nov 7, `Settings::solver`, UCI option `Solver`, default
  on; not in `search_v2.py`): checkmates are proven losses, proofs pass up
  the tree with their distance to mate (win if any child is a proven loss,
  loss if all children are proven wins), selection treats proven children as
  exactly ±1 and stops at proven nodes, the root plays the fastest proven
  mate and the search stops once the root is won; `info` reports `score
  mate N`. With no proof in the tree the search is unchanged: `tree` (solver
  off there; `--solver` turns it on) matched the old binary on 30/30
  positions. Mate distances matched Stockfish 19 (mate in 1, K+Q v K mate in
  8, proven in 1.2 s). Played out against SF19 defending, 2 s a move: the
  old engine drew 2B+2N v K by the fifty-move rule (as against SF10 in the
  gauntlet), the solver mated in 19; K+R v K 17 → 13 moves. Built in
  `~/chessbot/v2cpp_solver/` on the cluster (launcher
  `run_engine_v2cpp_solver.sh`) so the live bot's binary stayed untouched;
  head to head with the old one, jobs 1957-1960 (1,600 nodes, no
  adjudication): **+301 =402 −297, +1 Elo (about ±7)** over 1,000 games;
  the solver proved mate in every one of its wins, and the old engine
  converted its own wins just as fast (median 127 plies both), so the
  failure is rare (huge material against a bare king, long searches) and
  the solver costs nothing elsewhere. **Live on the bot from Nov 7, 2:13
  pm**: copied over `v2cpp/v2cpp` by atomic rename between games; old
  binary and sources kept as `v2cpp/*.bak-2026-11-07`.
- `abengine/` — alpha-beta engine (`citrus_ab`) for small distilled nets:
  perft-verified move generator, the net's forward pass via Accelerate,
  policy-ordered PVS with TT and quiescence, UCI and `play` modes.
  `export_net.py` writes its weights; `ab_match.py` plays it against MCTS;
  `run_engine_ab.sh` is its launcher. `prune_distill.py` makes the small
  nets; `ab_search.py` is the Python prototype.

**NNUE (Oct 27)**

- `train_nnue.py` — (768 → H) × 2 → 1 SCReLU NNUE on fishtest records.
  Loads everything into RAM (random reads off NFS are too slow at
  ~665k positions/s), drops positions in check (8.4%) or whose best move
  is a capture or promotion (15.4%), and puts each fishtest test on one
  scale with `data/scale_drift.json`. `--wdl` blends in the game result.
  **Has a self-test** (`--self-test`): filters against python-chess,
  features identical on mirrored positions. 300k steps of 16,384 take ~2 h
  on one A4000. Nets so far: `nnue256` (Stockfish eval only) and
  `nnue256w` (30% game result), 300k steps each. nnue256 on the Lichess
  yardstick: value error 0.2265 (first 10,240), 0.2536 (all 200k).
  **Lichess evals too since Nov 14**: `.result` files are optional (needed
  only for `--wdl`), the scale fix touches only fishtest files, and `--data`
  takes a comma-separated list in order, so `data/evals_new.bin,data/evals_d22.bin`
  holds out exactly `evals_d22_valtail.bin` (checked byte for byte), as
  train_v2.py does. Self-test PASS on the Lichess data; 71.5% of records kept
  (8.6% in check, 19.9% capture or promotion). `nnue256L` (job 3008): nnue256's
  recipe on the Lichess evals, cosine 1e-3 to 1e-5.
- `export_nnue.py` — quantises a checkpoint for the engine (feature
  transformer ×255 int16, output ×64, bias ×255×64) to `abengine/X.nnue`,
  plus `X.nnue.check`: positions with the exact integer eval the engine must
  print. Quantisation costs ~5 cp on average (10 for nnue256w).
- `abengine/nnue.h` — the integer evaluation with an incremental
  accumulator. **`citrus_ab nnuecheck X.nnue X.nnue.check` must print
  PASS**: identical to Python's integer reference on 2,000 positions, and
  incremental updates equal a full refresh at every node of 7.1M perft
  nodes covering every move kind (en passant, castling, promotions). On one
  M4 core: update 19-24 ns, evaluate 36 ns, refresh 450 ns; perft with
  update and leaf evaluation 10.7M nodes/s (`citrus_ab nnuespeed`).
- `abengine/nsearch.h` — the NNUE engine's search: PVS with classic
  ordering (TT move, MVV-LVA, killers, history), reverse futility, null
  move, late move pruning, futility, log-log LMR, check extension,
  aspiration windows, quiescence with delta pruning, Lazy SMP. **A weights
  file ending `.nnue` runs it** (`citrus_ab --weights abengine/nnue256.nnue`,
  UCI name "Citrus NNUE"; also `play`). `citrus_ab nbench X.nnue [S] [T]`
  for depth and speed (~4M nodes/s on one M4 core, depth 12-14 in 2 s in
  middlegames), `citrus_ab ntactics X.nnue` for 12 known tactics.
- `uci_match.py` — any two UCI engines, openings played in colour-swapped
  pairs (the pair is the statistical unit), `--nodes` or `--time` a move,
  adjudication at 1,000 cp. Shard with `--seed` on a CPU node.
  **Since Nov 7 it ends draws only once they happen** (an actual threefold,
  100 plies without capture or pawn move), as cutechess and CCRL do. Before,
  `is_game_over(claim_draw=True)` stopped a game whenever a draw *could be
  claimed*, including one move before a repetition: all 48 repetition draws
  of the Nov 6 gauntlet ended that way, 8 with Citrus clearly winning.
  Matches before Nov 7 were scored under the old rule.
- `scale_drift.py` — is the fishtest data on one eval scale? Re-searches
  150 positions per test with one Stockfish. **It is not** (chi-square
  11.8 per test): Jan–Jul ≈ 0.95 of SF19 depth 18, Aug 2 – Sep 2 ≈ 0.85
  (+1.00 wins 84% there, not 74%), from Sep 3 ≈ 1.05. 12% of records sit
  more than 10% off the pooled scale.

**Frontier NNUE (Nov 17)** — `nnue/` (Rust crate `citrus-nnue`) and
`abengine/cnnue.h`. Jimmy's direction: start from a full modern
architecture, trained from scratch, on the cluster.

- **Trainer choice, measured** (one A4000, 8 cores, the same Leela binpack):
  nnue-pytorch's default Stockfish net (threats) **54-60k positions/s** (64k
  batch runs out of memory), 92k without threats; bullet's examples/advanced
  (which has Stockfish-style threats too) **449-535k/s**: ~9x. Both GPU-bound,
  CPU 18-32% of 8 cores. Bullet has no multi-GPU support. Chose bullet.
- **Inputs = Stockfish's, index for index**: K32H3 (73,728: 32 mirrored king
  squares x 3 material states, + 768 factoriser in training), Full_Threats
  (59,808), PP_3Wide (4,560). `nnue/src/features.rs`; `featcheck.sh` compares
  `featdump` with `ref/npt_featdump.cpp` (nnue-pytorch's own C++ compiled in):
  **byte-identical on 2,434,921 positions**, both views, all blocks. The engine
  (`citrus_ab cfeat`) matches too: identical on 20,000 sampled positions
  (`engcheck.sh feat`).
- **Net** (`src/bin/train.rs`, bullet pinned at 5d70177): 1024 per view,
  CReLU, pairwise -> 512; 8 layer stacks by (pieces - 1) / 4: 1024 -> 16,
  [x, x^2] -> 32 -> 32 -> 1; sigmoid MSE against an eval/result blend, scale
  400; quantised K block int16, threats/pairs int8 (bullet examples/advanced's
  scheme); `quantised.bin` is 217,076,288 bytes. Compared with Stockfish's
  trainer master: same inputs and first layer; Stockfish has 192 layer stacks
  with shared factors, squared activations at both hidden layers, a skip and
  an output reading both layers, int8 K block, a power-law loss.
- **Data streams from HuggingFace** (`src/stream.rs`): no disk (GPU nodes have
  29 GB of /tmp, home quota is small). Binpack chunks are `BINP` + u32 length,
  so a dropped connection resumes with a Range request at the next chunk;
  tested: the first 3M positions hash the same with a forced reconnect every 7
  chunks. Filters: ply >= 16, |score| < 10,000, no capture/promotion/en
  passant best move, not in check, then keep 50%. `data/sources.txt`: the 28
  plain (non-.q) files of vondele/linrock_relabel_1, _2 and
  master-binpacks_relabel, 468.5 GB, Triumviratus's sources minus test60:
  **2.82 bytes a position, ~166B positions, ~46B kept a pass**. Measured
  27 MB/s, 2.6M positions/s kept with 4 streams: ~5x what training uses.
- **c1** (job 3155, Nov 17 2:30 pm, coral09; follow-up 3158 resumes if it
  runs out): 400 superbatches x 100M, batch 65,536, lr 1e-3 cosine to 1e-5,
  warmup 1,000 batches, WDL 0.2 -> 0.4. ~376k positions/s, ~29.5 h.
  `train.sh NAME ARGS` builds in node /tmp and resumes from the latest
  checkpoint by itself; `runs/c1/` keeps the latest full checkpoint (~2 GB,
  incl. AdamW state) and `runs/c1/nets/c1-sbN.bin` every 20 superbatches.
  Smoke test (40M positions): start position +46, missing White queen -487,
  missing Black queen +415.
- **Engine** (`abengine/cnnue.h`, weights `X.cnue` = a quantised.bin):
  int16 accumulator, pairwise to uint8, L1 in integers, L2/L3 in float. Each
  node regenerates its sorted feature lists and applies the difference from
  its parent's (no special cases for discovered attacks); a change of king
  bucket, material state or mirror side rebuilds that view. `nsearch.h` is
  now a template over an eval policy (`SmallNet` = nnue.h, `Frontier` =
  cnnue.h); nnuecheck unchanged (PASS). Commands: `cfeat`, `ceval`, `ccheck`,
  and `nbench`/`ntactics`/`play`/UCI take a `.cnue`.
- **c1 finished** Nov 18, 7:24 pm: all 400 superbatches (40B positions), lr
  decayed to 1e-5, 28 h 56 min. Final net **`abengine/c1-sb400.cnue`** (on the
  cluster; the Mac has only `c1-sb20.cnue`), also `nnue/runs/c1/nets/c1-sb400.bin`.
  Rebuilt Nov 19 from the checkpoint's optimiser weights (`train --resume DIR
  --save-quantised FILE`; see "Things that have already gone wrong"). Engine
  check on it (`nnue/engcheck.sh net`): PASS, 0 mismatches incremental vs
  refresh over 595k nodes; engine vs bullet's float net 12.5 cp mean |diff|
  (7.0 within ±300 cp).
- **c1-sb400 vs l12wk_cos, 0.5 s a move** (Nov 19, jobs 3314-3317, one GPU
  node each, `-c 8`): `uci_match.py --a "./abengine/citrus_ab --weights
  abengine/c1-sb400.cnue" --a-opt Threads=8 --b ./run_engine_v2cpp_new.sh
  --b-opt Checkpoint=checkpoints/l12wk_cos_final.pt,Backend=torch --time 0.5
  --games 250 --seed S --restart-every 5 --net-evals b`, seeds 1-4. So c1
  searches on the node's 8 CPU cores, l12wk_cos on its A4000 (the bot's
  engine and settings); one engine thinks at a time. Logs
  `logs/c1sb400_vs_l12wk_05s_sS.out`, PGNs `data/c1sb400_vs_l12wk_05s_sS.pgn`.
  **Result: c1 +120 =400 −474 over 994 games, 32.6%, about −130 Elo** (seeds
  −120 to −139). Two failure modes. From the same lopsided opening (l12wk's
  first eval ≥ 1.5, colour-swapped pair) l12wk converted 282 of 327 (86%), c1
  104 of 337 (31%, 189 draws): in 196 games both engines agreed c1 was clearly
  winning and it did not win (fifty moves 64, threefold 53, 400-ply limit 29,
  insufficient material 27). From level openings it was slowly outplayed
  (−160 over 218 games; 178 of 213 level-start losses a gradual slide, 35 a
  sudden drop of 2+ pawns). No colour bug: the deficit is the same either
  colour.
- **Why c1 lost: the gap tests** (Nov 19, `gap/`, jobs 3326-3337 on coral10-13,
  outputs `~/chessbot/gap/out_*`, logs `logs/gap_*`). `gap/extract_sets.py`
  pulls position sets from the match PGNs; `speed.py` + `cnnue_speed.cpp`
  (J1), `probe_won.py` (J2, static evals on Syzygy positions), `probe_time.py`
  (J3, c1 at 0.5 s / 5 s against Stockfish 19's verdict), `convert.py` (the
  attacker plays the good side of 30 lopsided match openings; not converted at
  a Syzygy draw or 200 plies; match baseline on the same starts and rule
  `baseline.py`: c1 7/30, l12wk 27/30). Findings:
  - **c1 searches far too little.** 0.5 s, 8 threads: 870k nodes/s, depth 9.5;
    Stockfish 19 2.8M, depth 17 (1 thread: 106k vs 324k). Per move the frontier
    eval costs ~6.7 µs to update (mostly regenerating and sorting the feature
    lists, 7 µs for both views; only ~2 K rows and ~8 threat rows change) and
    ~4 µs forward: ~93k evaluations/s a core. So it is slower per node *and*
    gets much less depth per node (pruning/reductions). No CPU contention from
    l12wk's process (nodes/s in the match = alone, ratio 1.00); time used 0.34
    s a move against l12wk's 0.40. More time fixes much of it: on 150
    slide positions c1's mean loss 30.6 cp at 0.5 s → 14.7 at 5 s (l12wk 19.6
    at 0.5 s); conversions at 2 s a move 15/30 against 7 (10 gained, 2 lost,
    sign p 0.04), 14 of the 15 failures at the 200-ply cap.
  - **c1's static eval lacks endgame knowledge.** 3,599 random 3-5 piece
    positions, win against draw inside each material class (AUC, 0.5 = chance):
    l12wk 0.99, mix_best 0.99, Stockfish 19 static 0.86, c1 0.73. c1 scores won
    KRvKB and KRvKN at ~2 cp like the draws, KBPvKB wins 30; where it knows, it
    is not flat (KQvK +1006, KRvK +736). Likely cause to check: the training
    filter drops |score| ≥ 10,000, i.e. tablebase- and mate-scored positions.
  - **The compressed scale is not the cause.** mix_best (tanh, as compressed)
    on `v2cpp_new` converts 27/30, exactly l12wk's figure, so the old MCTS
    conversion trouble was engine-side (draw rules, search, tree reuse, solver).
  - **Not informative:** a material + fifty-move eval patch (`abengine_conv/`,
    built from `gap/patch_conv.py`) 7/30, 5 gained 5 lost; it only acts past
    |eval| 300, so not where c1 thinks it is drawn. l12wk with uniform priors
    (`Smooth=1.0`) 1/30, mated in 21: without its policy it collapses
    everywhere, so this says nothing about endgame tie-breaking.
  - **Not run:** the progress test (does the eval rise after a DTZ-reducing
    move?): the tablebases here are only the 144 WDL files (`.rtbw`), no DTZ.
    Copied to `data/syzygy_probe/`, not `syzygy/`, because v2cpp's `Syzygy`
    option defaults to `syzygy/` and would change l12wk's play.
- **c2** (jobs 3206 → 3216 → 3312, a self-resubmitting chain): an open-ended
  committee-of-experts run (`nnue/src/bin/train_moe.rs`,
  `train_moe_forever.sh`, 4 expert heads behind a learned gate on c1's
  inputs). Separate from c1. `nnue/stop_run.sh c2` stops the chain.

**ChessFormer (Nov 21)** — a Transformer in place of the CNN trunk, after
Monroe 2024, "Mastering Chess with a Transformer Model" (arXiv 2409.12272, the
Lc0 team's ChessFormer), adapted by Jimmy to this project's input and policy.

- `chessformer.py`, `ChessFormerV2`: the (B, 17, 8, 8) planes become 64 square
  tokens (B, 64, 17); linear projection plus learned per-square additive and
  multiplicative offsets; 8 Post-LN encoder layers, d_model 256, 8 heads, Mish
  feed-forward 256, DeepNet residual scaling, RMSNorm (no centering, no biases),
  bias-free QKV, Shaw et al. (2018) 2D relative positions (a^Q, a^K, a^V; the
  paper's ablation found these clearly best). Policy head: 64x64 scaled
  dot-product attention plus underpromotion logits, scattered into the 4,672
  `MOVE_LOOKUP` outputs. Value head as l12wk_cos's (16 → 256 → 1 tanh) but
  RMSNorm instead of BatchNorm, plus a categorical eval-bucket head and a
  detached value-error head (auxiliaries). 5.45M parameters (trunk 4.54M).
  `train_v2.py --arch cf6m` builds it (`--blocks` = layers, `--channels` =
  d_model); `search_v2.load` loads it. `train_v2.py` also gained `--val FILE`,
  `--swa-from N --swa-every K` (stochastic weight averaging, as the paper's final
  checkpoints) and `--ddp-bf16` (bf16 gradient hook).
- **Differences from the paper's CF-6M:** the paper's input is 112 features a
  square (the current and **7 previous positions**, castling/en passant, the
  fifty-move count, repetition flags); ours is the 17 single-position planes.
  The paper trained on ~53M Lc0 self-play games (~10B positions) with Nadam;
  ours on 288.7M Lichess positions (Stockfish evals) with AdamW. The paper's
  CF-6M played at 2105 Elo on policy alone (no search) against AlphaZero's
  1620 at 8x the FLOPS. **Plan (Jimmy, Nov 22): fine-tune with history once it
  is available** (the paper's 8 positions).
- Training speed, one A4000 (`multinode/cf_batch_bench.py`, Nov 21): ~2,900-
  3,000 positions/s at any batch 256-2,048 (half the CNN 12×256's ~6,000);
  2 GPUs one node 5,750-5,900; **6 GPUs over 3 nodes (`cf_probe6.sh`) 16,043
  (512 a GPU) and 17,054 (1,024 a GPU, 5.7x one GPU)**, bf16 gradient hook.
- **cf6m** (jobs 3690-3692, coral10-12, `multinode/cf_train.sh A|B|C 302`, 3
  single-node jobs meeting in `multinode/rdv/302`, started Nov 21 7:18 pm, 48 h
  limit): from scratch on `data/evals_new.bin,data/evals_d22.bin` (both copied
  back to the cluster), validation `data/evals_d22_valtail.bin`, batch 1,024 a
  GPU (6,144 a step), lr 1e-3, warmup 3k, cosine to 1e-5 at 456,667 steps (~9.7
  passes), SWA every 500 steps from 365,000, copies at 100k/200k/300k/400k
  (`checkpoints/cf6m_step*.pt`, `cf6m_best.pt`, `cf6m_latest.pt`), log
  `logs/cf6m_302_A.out`. ~16,600 positions/s, 2.68 steps/s overall. At step
  258,000 (Nov 22, 10 pm): **validation top move 53.5%, value error 0.0989**
  (train_v2's log measure), the best numbers of any net here (compare lich12's
  log validation ~0.108, l10h5 51.8% / 0.114 on 20,480). Expected to finish
  ~6:35 pm Nov 23, ~40 min before the jobs' limit (7:18 pm); if it runs over it
  resumes from `cf6m_latest.pt` (restart all three jobs together). TorchScript
  and Core ML exports of cf6m already existed on the Mac from Nov 22 (8:46 am,
  12:49 pm); re-made Nov 23, 9:10 am from `cf6m_latest.pt` (step 364,000) and
  `cf6m_best.pt` (358,000: validation 54.2-54.3%, value error ~0.096). Sanity
  values beside l12wk_cos: start +0.054 / +0.062, White a knight up +0.81 (l12wk
  +0.95), K+R v K +1.000; top move from the start e2e4. That 358k best is kept
  on the Mac as `cf6m_best_step358k.*`; from Nov 23, 1:52 pm `cf6m_best.*` is
  step 392,000 (validation 54.4%, value error 0.0946; md5 matches the
  cluster's; start +0.067, knight up +0.814, K+R v K +1.000, e2e4).
  **Finished Nov 23, 6:34 pm**, all 456,667 steps (9.72 passes), lr at 1e-5;
  log validation at the end 54.5% / 0.0941. On the Mac (md5-checked):
  `cf6m_swa.pt` (+ `.ts`, `.coreml`; SWA every 500 steps from 365k) and
  `cf6m_final.pt` (the cluster's `cf6m_latest.pt` at the last step, with
  optimiser state); the 364k latest is kept as `cf6m_latest_step364k.*`.
  Scored on the Mac (MPS, fp32; value error = mean |v − tanh(cp/400)|, which
  reads ~0.005 lower than train_v2's log on the same net): first 10,240 /
  all 200k of the valtail, top move and value error — best (392k) 54.94% /
  0.0892, 56.13% / 0.1051; **final 54.78% / 0.0890, 56.23% / 0.1045; SWA
  54.90% / 0.0891, 56.25% / 0.1046**. SWA = final within noise: averaging
  over lr 1e-4 → 1e-5 bought nothing measurable. On all 200k, cf6m against
  lich12's 0.127 (fit_gap, Oct 29) is the clearest gap to the CNNs. No match
  result in the C++ engine recorded yet.
- **Why the transformer is slow, and the first fixes** (Nov 24, coral11,
  `cf_profile.sh`; bot stopped for it). Per position cf6m needs 0.52 GFLOP
  against l12wk_cos's 2.05, but its TorchScript graph has 321 compute ops a
  pass against 71 (5 einsums a layer for the Shaw terms, hand-written RMSNorm
  ×17, separate residual mul/adds), each a small kernel at the engine's batch
  of 48. Float16, A4000, one forward pass: **l12wk_cos 3.08 ms at batch 48
  with 2.99 ms of GPU work (GPU 97% busy, compute-bound); cf6m 11.44 ms with
  only 4.48 ms of GPU work (39% busy) and 307 kernels, and batch 96 costs the
  same 11.69 ms** — limited by dispatching ops from the CPU, not by the GPU.
  31% of its GPU time is strided copies (`elementwise_kernel`, 108 a pass,
  mostly einsum permutes). `chessformer_fast.py --ckpt X.pt [--fused]` builds
  an inference-only copy: **exact** (`X_fast.ts`: the weight-only
  relative-position gathers, the position-only logit term and the policy
  gather indices computed once; outputs bit-identical on 2,048 positions;
  284 ops, 258 kernels, 9.63 ms, +19%) and **fused** (`X_fused.ts`: also
  F.rms_norm, add(alpha=), addcmul; max diff 1e-4 policy logit, 6e-7 value,
  same top move 100%; 187 ops, 242 kernels, 9.43 ms, +21%). The engine takes
  a `.ts` path as Checkpoint directly. Engine nodes/s, 2 s a move, moves 3-8
  of one game (noisy: trees differ): cf6m_swa torch ~8,000, fast ~9,600,
  fused ~11,500, **fused + `Backend=torch+torch` ~15,800 (2.0x, 86% of
  l12wk_cos's ~18,300)**; l12wk_cos torch+torch ~19,800 (+8%: already
  GPU-bound). Two lanes help the transformer because one CPU thread's dispatch
  overlaps the other batch's GPU work. Not yet strength-tested (two batches in
  flight change the search). Next lever: CUDA graphs or AOTInductor (GPU work
  is ~3.3 ms of the 9.4 ms pass, so up to ~2.9x a lane).
- **CUDA graphs, Nov 24** (`cf_graphs.py`, coral11; `cf_graph_check.sh`,
  coral12). One float16 pass of cf6m_swa_fused at batch 48, Python, A4000:
  TorchScript 7.36 ms; **+ CUDA graph 3.26 ms (2.3x)**; eager + graph 3.71;
  torch.compile (Inductor's fused kernels) 3.79, + graph **2.58 ms**;
  AOTInductor 2.82 ms (its graph capture failed); l12wk_cos 3.22 ms, + graph
  3.12. With a graph, batch 96 costs ~2x batch 48: the pass is GPU-bound now.
  All within float16 rounding of a float32 reference (99.6-99.8% same top
  move, value within ~0.007). **In the engine** (`v2cpp_graph/`, launcher
  `run_engine_v2cpp_graph.sh`; `net.h` on the Mac too): `V2CPP_CUDA_GRAPH=1`
  records each torch lane's forward pass at its batch on its own stream while
  the lane starts (so before the first `go`, which also removes the slow first
  searches of every game), and each call copies the planes in and replays it;
  a short batch fills the first n rows. Builds only where libtorch_cuda is
  (`-DV2CPP_CUDA`; headers from `/usr/local/cuda/include`, pip's lack
  `crt/host_config.h`; `libcudart.so.13` from site-packages). Off by default.
  Not bit-identical to plain calls (plain calls run batch-size-specific
  kernels, the graph always batch 48's): on 19 positions × 1,600 sims, one
  lane, l12wk_cos chose the same move 19/19, one-visit child values median
  |diff| 0, max 0.0017, 0.5% of visits moved; graph off twice was identical.
  **Engine nodes/s, 2 s a move, moves 3-8: cf6m_swa_fused torch 11,500 →
  graph 20,100 (and ~17,600 from the first move); graph + torch+torch
  22,900. l12wk_cos torch 18,600 → graph 19,600, graph + torch+torch
  24,100.** So against the bot's old cf6m setup (~8,000) the fused export
  plus a graph is ~2.5x, one lane, rounding-level differences only. Further
  headroom: Inductor's fused kernels cut the GPU work ~20% (2.58 vs 3.26 ms)
  but need AOTInductor in the engine; two lanes need a strength test.

**v1, retired (the bot has run v2 since Sep)**

`train.py`, `train_evals.py`, `finetune.py`, `search.py`,
`search_batched.py`, `play.py`, `match.py`, `print_match.py`, `analyse.py`,
`uci.py`, `run_engine.sh`

**Shared, encoding-agnostic**

- `quiescence.py` — batched negamax with stand-pat
- `endgame.py` — Syzygy tablebase probe (3-4-5 piece, in `syzygy/`)
- `extract_evals.py`, `extract.py`, `extract_engine.py` — data extraction
- `build_book.py` — Polyglot opening book from Stockfish analysis

**Data on the cluster**

- **Nov 21-22: much of the cluster moved to Jimmy's external SSD** (Claude
  cannot see it): `loop/` (both Gumbel runs), `nnue/` (the frontier NNUE crate,
  c1/c2/c2d runs and nets), `abengine/` (with its `.cnue` nets), older logs. The
  Mac still has the code; ask Jimmy before assuming a cluster path exists.
  `data/evals_d22.bin` and `data/evals_new.bin` are back on the cluster (for
  cf6m).
- **Nov 22-23 cleanup — done Nov 23, ~7 pm.** Started Nov 22, paused by
  Jimmy at ~3.1 of 3.9 GB, finished on his word: all 68 files copied to the
  Mac's `data/archive/cluster_2026-11-22/` (same paths under it, `manifest.txt`
  = the list), md5 on both sides identical for all 68 (`md5_cluster.txt`,
  `md5_mac.txt` beside them), then deleted on the cluster. Quota 47.4 → 43.4 GB
  used. **These now exist only on the Mac.** The list, 68 files, 3.9 GB: the
  October self-play labels
  `data/labels_sp{3,4,5,6}_*.bin`, `mix_v3_{new,old}.bin`, `weak_v3_*`,
  `weak_sp3_*`, `weak_sp5_new`, `weak_all`, `mix25`, `mix_hardprev`,
  `hard_preview`, `weak_[0-3]`, `weak2_*`, `weakness*.bin`, and
  `checkpoints/l12bt4v_*` (the Nov 18 BT4 value-head nets). Kept on the cluster:
  the eval files and yardstick, `weak_wk12_oldsame.bin`, `weak_gw_*`, `calib.json`
  and the match PGNs.
- `data/sf19/` (Nov 23) — four fishtest tests with **Stockfish 19 (`edb0d9d`)
  as Base** against four master commits, from Jimmy (Mac copy in `SF19 dev/`;
  md5 identical both sides, 341 MB gzipped): `6aad8aec…` (Sep 19, master
  `e7b67b9b`, +3.0), `6abd5999…` (Oct 1, `49ea5ded`, +2.6), `6ace5cbc…` (Oct 14,
  `5c4cef0b`, +7.8), `6af23325…` (Nov 9, `43e01e07`, +13.1; Elo master vs SF19,
  ~60k games each). **18,082,705 SF19 positions on one eval scale**, whole
  games, so usable with history: median depth 21-22, ~1.4-1.6 s a move; ~3%
  repeats within a test, ~3% of openings shared across tests; in a 10% sample
  of the Nov 9 test 38.6% within ±1 pawn, 15% beyond ±5, 7% mate scores. For
  the cf6m history fine-tune. Header build names are unreliable (a worker's
  compile date): go by the commit hashes.
  **Converted Nov 23** (job 3919, CPU, ~6.5 min a file): `convert_fishtest.py
  data/sf19/sf19_base data/sf19/*.pgn.gz --every 1 --side base` →
  `data/sf19/sf19_base.bin` + `.result`, Stockfish 19's moves only (`--side`
  added that day; checked on 200 games: base + new = both, and identical to an
  independent replay). First test 4,517,535 positions (the PGN scan counted
  190 more eval comments, 0.004%). No history, no de-duplication.
- **cf6m_sf19** (job 3920, queued Nov 23 ~7:30 pm behind the conversion;
  coral10-12 were draining for a reboot and 08/09/13 full, so it waits for 2
  free GPUs on one node): `cf_sf19_ft.sh cf6m_sf19` — cf6m_swa.pt fine-tuned by
  the l12wk_cos recipe (wk12_ft.sh cosine): 2 GPUs × 512, 25% of each batch
  from sf19_base.bin, the rest rehearsal from the Lichess evals, lr 1e-4,
  warmup 200, cosine to 1e-5, steps = records × 2 / 256 (each SF19 record seen
  ~twice, ~141k steps), copies at ¼, ½, ¾; no history, no SWA, no compile.
  Expected ~7 h at ~5,800 positions/s once running. Log `logs/cf6m_sf19.out`,
  then `checkpoints/cf6m_sf19_final.pt`. Caveat: the SF19 evals and the
  Lichess rehearsal may not share one eval scale (not measured).
  Started 7:57 pm on coral08, 5.4 steps/s (~5,570 pos/s), 141,260 steps, end
  ~3 am Nov 24. The log's validation is the first 10,240 of each set (SF19's
  = ~140 consecutive games, noisy) and looked flat. **¼ snapshot (step 35,315)
  scored on the Mac, full sets** (Mac measure, see above; SF19 held-out =
  the file's last 180,813, copied to the Mac as `data/sf19/sf19_base_val.bin`):
  SF19 cf6m_swa 48.69% / 0.1310 → 48.97% / 0.1192; **Lichess 200k 56.25% /
  0.1046 → 55.66% / 0.1090, worse**. Not the eval scale: on Lichess the
  slope of prediction against label (|label| < 0.9) stayed 0.833 → 0.832 and
  the bias +0.003 → +0.004, so the evals got noisier, not stretched; on SF19
  the slope rose 0.69 → 0.76 (it is learning that set). Likely the restart at
  lr 1e-4 after the main run had annealed to 1e-5; check at ½ and the end.
  **Finished Nov 24, 2:51 am** (`cf6m_sf19_final.pt`, on the Mac too, md5
  checked). Full sets, Mac measure, SF19 held-out / Lichess 200k, top move /
  value error: start 48.69% / 0.1310, 56.25% / 0.1046; ¼ 48.97 / 0.1192,
  55.66 / 0.1090; ½ (70,630) 49.17 / 0.1162, 55.84 / 0.1079; ¾ (105,945) 49.30
  / 0.1163, 56.08 / 0.1070; **final 49.37 / 0.1155, 56.11 / 0.1066**. So the
  lr explanation held: Lichess recovered as the rate fell, to −0.14 points and
  +0.002 value error against the start, while SF19 kept +0.7 points and
  −0.0155. **Match against cf6m_swa started Nov 25, ~9:55 am**: both in the
  bot setup (`chessformer_fast.py --fused` export `cf6m_sf19_final_fused.ts`,
  md5-checked on the cluster; CUDA graphs, one lane, cpuct 2.5), 0.5 s a move,
  `cf_pair_match.sh A.ts B.ts sf19ft_vs_swa SEED 126`, 8 shards (jobs
  4210-4217, coral08-11), ~1,000 games; progress `ssh teach
  chessbot/match_status.sh sf19ft_vs_swa` (scores from the fine-tune's side).
  **Result: level. +267 =462 −279 over 1,008 games, 49.4%, −4 Elo (−20 to
  +12).** The SF19 fine-tune's gains on SF19-like positions bought nothing in
  play; the bot stays on cf6m_swa.
- **A second, BT4-trained value head on cf6m** (Nov 25, Jimmy; the first
  step of his gate idea): `train_bt4_head_cf.py` + `bt4_head_cf.sh`, job 4293,
  coral09, log `logs/bt4_head_cf.out`. A copy of cf6m_swa's value head
  (value_proj 256 → 16 + RMSNorm, value_fc 1,024 → 256 → 1, tanh; 266,769
  parameters) added beside the original as `value_proj_bt4` / `value_fc_bt4`,
  everything else frozen and run without gradients; trained on Leela BT4's
  evals streamed by `nnue/bin/stream_records` (the crate's source copied back
  from the Mac into `~/chessbot/nnue/`, built in the node's /tmp; the BT4
  validation file `nnue/data/val_aug23.txt` rebuilt as `make_val.sh` did),
  target tanh(score / S), lr 1e-3 warmup 1k cosine to 1e-5, 150k steps ×
  1,024, ~8,900 positions/s (~5 h). Calibration against cf6m's own head: **S
  = 2110** (least squares; correlation 0.949), median-ratio cross-check 1531
  (l12wk_cos's were 1630 / 1127). Step 0, value error original / new head:
  yardstick 0.1044, BT4 unseen 0.0864, SF19 held-out 0.1307 (cf6m untrained
  on BT4 already matches the CNN's BT4-trained head's 0.0867). Saves
  `checkpoints/cf6m_bt4h_{best,final}.pt` (both heads, for the gate) and
  `cf6m_bt4h_bt4only_{best,final}.pt` (the BT4 head as the only value head:
  plays and exports like any cf6m). **Finished Nov 25, 9:15 pm**, all 150k
  steps; final, original / new head: yardstick 0.1044 / 0.1260, BT4 unseen
  0.0864 / **0.0594** (best = final), SF19 held-out 0.1307 / 0.1470. Most of
  the change came in the first 10k steps. No game test yet.
  **The gate** (Nov 25, Jimmy's design, `train_gate_cf.py` + `gate_cf.sh`,
  job 4349, coral13, log `logs/gate_cf.out`): value = v_sf + w (v_bt4 − v_sf),
  w = sigmoid(MLP(mean trunk token, v_sf, v_bt4, v_bt4 − v_sf)), 259 → 64 → 1,
  ~16.7k parameters, everything else frozen (features computed once, 677 s for
  6.2M positions; training 45 s). Target the **game result** (side to move),
  each contender with its own calibration result ≈ tanh(a · atanh(value)), so
  only choosing counts, not scale. Data: SF19 4M positions (held out the last
  180,813) + BT4 1.95M (`val_aug23.txt` minus its first 50,000 held out, and
  `nnue/data/gate_bt4_jul22.txt`, 1.5M from test80-2022-07-jul by `featdump
  --val`), batches half and half. **Held-out MSE against results, SF head /
  BT4 head / best constant blend / gate: SF19 0.18057 / 0.17431 / 0.17478 /
  0.16963; BT4 0.22399 / 0.21731 / 0.21762 / 0.21573.** So the BT4 head alone
  predicts results better than the original on both sources (−3.5% / −3.0%),
  the best constant blend (w 0.744) is no better than the BT4 head, and the
  gate is best (−2.7% / −0.7% against the BT4 head, −6.1% / −3.7% against the
  original): the gain is all from choosing per position. Its w spans 0.01-1.00
  and follows material: 2-10 pieces 0.73 (SF19) / 0.94 (BT4), 11-20 0.56 /
  0.63, 21-32 0.27 / 0.37 — the BT4 head in endgames, the original in
  openings. Calibration a 2.2-3.3: both heads are compressed relative to win
  rates. `checkpoints/cf6m_gate.pt` (gate + calibration, names the heads
  checkpoint); export `chessformer_fast.py --gate checkpoints/cf6m_gate.pt
  --fused` → `cf6m_gate_fused.ts` (policy = cf6m's, value = the mix; checked
  against the Python reference: value within 2.4e-7, top move 100%). In the
  bot's engine (graphs, torch): 16,500-18,600 nodes/s, the same as cf6m_swa.
  Once, its first search after loading returned 0 nodes and played Nh3;
  not reproduced in three later runs (each first search normal), cause
  unknown: watch first moves in any match.
  **Matches started Nov 25, 11:20 pm** (Jimmy: both, 2,000 games), each
  against cf6m_swa_fused in the bot's setup at 0.5 s a move,
  `cf_pair_match.sh`, 16 shards × 126 (seeds 1-16) as Slurm arrays capped at 3
  running each (`--array=1-16%3`; the cluster was mostly others'): **gate**
  (job 4378, `cf6m_gate_fused.ts`, logs `logs/gate_vs_swa_sN.out`) and
  **BT4-only** (job 4379, `cf6m_bt4h_bt4only_final_fused.ts`, the fused export
  of `cf6m_bt4h_bt4only_final.pt`; logs `logs/bt4only_vs_swa_sN.out`).
  Progress: `ssh teach chessbot/match_status.sh gate_vs_swa` / `bt4only_vs_swa`.
  **BT4-only stopped Nov 26 (Jimmy) at 1,568 games over 14 shards: +415 =648
  −505, 47.1%, −20 (−33 to −7).** The BT4 head alone is weaker in play,
  though it predicts game results better (gate section above).
  **Gate stopped Nov 26 (Jimmy) at 1,874 games: +531 =822 −521, 50.3%, +2
  (−10 to +14)**: level. Two more gates the same day (`train_gate_cf.py`):
  `--rescale-bt4` (BT4 head stretched by k 1.418 onto the original's scale
  first; `cf6m_gate_rs.pt`) fitted results *worse* (SF19 0.17215, BT4 0.21678
  against 0.16963 / 0.21573): the unscaled gate had partly been learning a
  per-position confidence, not only which head to trust. `--target eval`
  (SF19 positions only, target SF19's tanh(cp/400), no calibration;
  `cf6m_gate_eval.pt`) on SF19 held-out MSE 0.03685 against the SF head's
  0.03882 (mean w 0.11, BT4 mostly in endgames). On the Lichess yardstick
  (`gate_check_val.py`, the raw mix the engine plays) every gate is worse than
  the SF head alone (0.1044): eval gate 0.1104, result gates 0.1133 / 0.1149.
  Gate cost in the engine (`gate_speed.py`, A4000, float16, CUDA graph): +1.4%
  a forward pass at batch 48 (3.379 vs 3.331 ms), +4-5% without the graph.
  **Eval gate vs swa** (job 4472, `cf6m_gate_eval_fused.ts`, logs
  `logs/gateeval_vs_swa_sN.out`), stopped by Jimmy at **714 games: +217 =298
  −199, 51.3%, +9 (−11 to +28)**: not significant, a shade better than the
  result-trained gate.
- **A third head on Incipit's self-play** (Nov 26, Jimmy): Incipit
  (github.com/adamtwiss/incipit, alpha-beta NNUE, strength unpublished) bootstrapped
  from a hand-written eval with no other engine's data; its data
  (huggingface.co/datasets/adamtwiss/incipit-data, CC BY 4.0, 49.3B positions,
  viriformat) has `cal2/` copies scored 400 logit(E) under each set's WDL fit, so
  tanh(score/800) = expected result (checked: −0.968 predicted vs −0.968 actual
  when clearly lost). `convert_incipit.py` (`--self-test` replays every move with
  python-chess; castling is king-takes-rook) → EVAL_RECORD + `.result`, BT4-stream
  filters (72% kept). Set cal2/cb15 (newest net 68AF0045, GM-book openings, 8k
  nodes). Calibration (`incipit_head.sh calib`, job 4493): S = 2230 against cf6m's
  head (so cf6m's value is ~2.8x more cautious than win rates, as the gate's
  calibration a 2.2-3.3 said); Incipit correlates 0.960 / 0.965 with the original /
  BT4 heads, which correlate 0.985 with each other. Head run (`incipit_head.sh
  train`, job 4494, `train_inc_head_cf.py`, BT4 head's recipe, on top of
  cf6m_bt4h_final so the result has three heads): 41.6M positions of cb15_00-04
  (two of six conversions were killed for memory; the converter now writes in
  chunks), held-out cb15_31's first 200k (`data/incipit/inc_val.bin`). Step 70k,
  original / BT4 / Incipit head: yardstick 0.1044 / 0.1260 / 0.1319, Incipit
  0.0854 / 0.0776 / 0.0598, BT4 0.0864 / 0.0594 / 0.0684, SF19 0.1307 / 0.1470 /
  0.1459. Saves `checkpoints/cf6m_inch_{best,final}.pt`, `cf6m_inch_inconly_*`.
  **Three mixers** (`train_gate3_cf.py`, `gate3_pipeline.sh`, job 4513 after
  4494): `hier` (Jimmy's three layers: g1 SF/BT4 fitted to SF19's eval on SF19
  positions, g2 BT4/Incipit fitted to BT4's eval on BT4 positions, g3 between their
  outputs fitted to SF19's eval), `res3` (softmax over the three, fitted to game
  results on thirds SF19 / BT4 / Incipit, `data/incipit/inc_gate.bin` = every 5th of
  cb15_20), `sf3` (the softmax fitted to SF19's eval). Exports `chessformer_fast.py
  --gate3 X.pt --fused`. Matches vs cf6m_swa queued after the pipeline (Jimmy: yes):
  jobs 4514-4516, 8 shards × 126 each, 2 at a time, tags `g3hier_vs_swa`,
  `g3res3_vs_swa`, `g3sf3_vs_swa` (`match_status.sh TAG g3hier` etc.).
  (The head job was marked FAILED by Slurm for the two killed conversions, so
  the `afterok` pipeline never started until its dependency was cleared by hand:
  chain on `afterany` plus a check that the checkpoint exists.) Held-out (mean
  |error| vs eval, Lichess / SF19): SF head 0.1044 / 0.1307, hier 0.1133 / 0.1258,
  sf3 0.1138 / 0.1242, res3 0.1242 / 0.1368; res3 best on results everywhere.
  **Matches, 1,008 games each vs cf6m_swa: hier +7 (−9 to +23), sf3 +2 (−14 to
  +18), res3 −11 (−27 to +5).** The Incipit head added nothing; dropped (Jimmy).
- **Nov 27 (Jimmy):** (1) cpuct tune for the SF19-eval gate
  (`cf6m_gate_eval_fused.ts`): `cf_cpuct.sh C SEED GAMES NET TAG` (now takes a net
  and tag), 1.5 and 2.0 vs 2.5, 4 × 126 each, jobs 4714-4715, logs
  `logs/gecpuct_C_sS.out`; `cpuct_status.sh gecpuct "1.5 2.0"`. (2) A WDL head as
  the third head (`train_wdl_head_cf.py`, job 4729): beside the SF and BT4 heads,
  1,024 → 256 → 3 logits, on SF19 (17.9M train, last 1% held out), target 0.5 × the
  eval's WDL + 0.5 × the result; SF19 fit a 102.7, b 17.8 (0 cp 99% drawn, +100
  wins 46%, +200 100%), so win − loss saturates by ~1.5 pawns. Smoke (2k steps):
  draw rate calibrated already (0.04/0.04 … 0.90/0.91). 50k steps →
  `cf6m_wdlh_{best,final}.pt`. (3) **Gate evolution** (`evolve_gates_cf.py`, job
  4732, after 4729 with `afterany` + checkpoint check): genomes of six two-input
  gates, primary + w (correction − primary), sources = SF / BT4 / WDL (win − loss
  mapped to tanh(cp/400) through the fit) or earlier gates, w blend (sigmoid) or
  signed (tanh), plus evolved context bits per gate (last- and layer-4 trunk token
  means, pieces, WDL draw probability, policy entropy and top probability);
  fitness MSE vs SF19 tanh(cp/400) on 200k validation, 2M training positions; pop
  32, 25 generations, elite 8; baseline a softmax gate over the three heads with
  every signal. Why context genes (Claude): with only wiring, any arrangement of
  such gates is a position-dependent weighted mix of the three heads, the class a
  single softmax gate already covers. Output `checkpoints/cf6m_evo.pt`, log
  `logs/evolve_gates.out`.
  **Result (Nov 27, 25 generations):** MSE vs SF19 eval, SF19 held-out / Lichess
  yardstick: SF head 0.0388 / 0.0354; softmax baseline (all signals) 0.0341 / 0.0527;
  evolved #1 0.0317 / 0.0550, #2 0.0317 / 0.0553, #3 0.0318 / 0.0517. So −18% on
  SF19 but ~+50% worse on Lichess, baseline too: the rich signals let the mix learn
  SF19's engine-game style and scale, not a better eval. Winners are SF ± WDL
  corrections reading the draw probability. The continuation (job 4748, `--seed-from
  --gen-offset`) crashed on `torch.load` (weights_only); not rerun.
  **`export_evo.py --evo X.pt --rank N --fused [--coreml]`**: the evolved design as one
  TorchScript net with every signal computed inside (checked against the Python path),
  and with `--coreml` the Neural Engine models beside it (`X.coreml/b{1..48}`). Lessons:
  `.to(dtype)` in a trace bakes the dtype in (float32 inside the engine's float16 net:
  "network failed on lane torch"; use `.type_as`); the WDL head's win − loss must be
  inverted in log space (float16 rounds a decided |win − loss| to exactly 1) and in
  closed form (a 32-step bisection converted to Core ML wrongly). Core ML vs TorchScript
  on 2,016 yardstick positions: mean value gap 0.0016, 99% within 0.013, max 0.10; top
  move 99.45%. The first engine start after an export compiles the Core ML models and
  its first search returns 0 nodes (bestmove g1h3): warm it once. Mac, ane+gpu: ~10.8k
  nodes/s. `checkpoints/cf6m_evo_r2_fused.{ts,coreml}`.
  **The 0-node first search, found Nov 27:** not Core ML only. Every lane loads in
  its own thread (CUDA graph capture, Core ML compile), and a search started right
  after loading found no lane ready, threw "no lane is ready" and played from an
  empty tree (g1h3 / Nh3), once per fresh engine; bigger nets (the gates) take long
  enough to hit it. Fixed in `v2cpp_graph2/` on the cluster (copy of `v2cpp_graph/`):
  `Net::wait_ready()` (waits on `done_cv` until a lane is up or all are dead), called
  at `isready` and before the root's first evaluation; launcher
  `run_engine_bot_graph2.sh`. Checked: fresh engines' first searches 25-30k nodes in
  1.4 s for both evolved #2 and cf6m_swa. The bot's `v2cpp_graph/` is unchanged; the
  Mac's `v2cpp/` not yet patched. `cf_pair_match.sh` takes `LAUNCHER=...`.
  **Evolved #2 vs cf6m_swa** (job 4800, both on `run_engine_bot_graph2.sh`, 8 × 126,
  0.5 s a move): stopped by Jimmy at **796 games, +172 =359 −265, 44.2%, −41 (−59 to
  −23)**, as its Lichess-yardstick error (+56%) predicted.
  **Evolution on Lichess positions** (Jimmy, Nov 27 evening; job 4826,
  `evolve_lichess.sh`): `evolve_gates_cf.py --pool lichess`, train 2M and validation
  200k drawn uniformly at random and disjoint from all 288.7M Lichess evals
  (evals_new + evals_d22), fitness MSE vs tanh(cp/400) there; 50 generations; final
  report on SF19 held-out and the yardstick (never selected on). Caveat: those 288.7M
  are cf6m's own training data, where its SF head fits ~0.01 better than on unseen
  positions (fit_gap), so the fitness may favour the SF head; the yardstick (held out
  from training) is the honest check. Output `checkpoints/cf6m_evo_lichess.pt`, log
  `logs/evolve_lichess.out`.
  **Result (finished 10:50 pm, 50 generations): nothing.** MSE val / SF19 held-out /
  yardstick: SF head 0.02871 / 0.03882 / 0.03544; softmax baseline identical; best
  evolved (#2) 0.02870 / 0.03886 / 0.03540 (mean |error| on the yardstick 0.1041 vs
  0.1044). Every design learned to pass the SF head through. The SF head's own gap,
  0.0287 on positions it trained on vs 0.0354 on the held-out yardstick, is what any
  correction had to beat. **Conclusion of the gate line (Nov 25-27):** fitted to one
  dataset's evals, a mix learns that dataset's style (SF19: −41 Elo in play); fitted
  to cf6m's own data, it keeps the SF head. No gate measured a gain in games.
  **Lichess-evolved #2 vs cf6m_swa anyway** (Jimmy, Nov 27, 11 pm): export
  `checkpoints/cf6m_evoL_r2_fused.ts` (matches Python: value max 1.4e-3, mean 3e-6,
  top move 100%; first searches normal on `run_engine_bot_graph2.sh`), job 4835, 8 ×
  126, 0.5 s a move, tag `evoL2_vs_swa` (`match_status.sh evoL2_vs_swa evoLm`).
  **Result: +267 =452 −289 over 1,008 games, 48.9%, −8 (−24 to +8): level.**
- **Self-play loop on the transformer** (Jimmy, Nov 30, `sp/`): the srch24 recipe
  (Oct 19: 800-sim PUCT search labels, target = root visit distribution, top 24,
  and the root search value) with the Gumbel loop's self-updating teacher, on the
  BT4 stream. Jimmy's choices: start from cf6m_swa at lr 1e-4 (srch24's 5e-4 was
  for a fresh net), **value from the search only** (no BT4 / Stockfish anchor),
  all 12 GPUs yielding to others. New `v2cpp plabel` (v2cpp/main.cpp: glabel's
  stream/chunk/reload loop with ordinary PUCT; writes glabel's 176-byte layout so
  `train_gumbel.py` reads it unchanged; Mac test 64/64 labels sane). The Mac's
  `v2cpp/` also got the Nov 27 `wait_ready` fix (backups `*.bak-2026-11-30`).
  `train_gumbel.py` now takes a cf6m checkpoint (ChessFormerV2, no channels_last)
  and publishes the fused export (`chessformer_fast` FastChessFormer). Cluster
  build `v2cpp_sp/` (= the Mac source). **Speed: ~19.5-20 labels/s per A4000** at
  800 sims (16 or 48 trees alike, network 85-87% of the time, plain float16 calls,
  no CUDA graph in label mode), so ~215 labels/s with 11 actors, ~18.5M a day.
  Learner: batch 512, max reuse 8 (so ≤ ~1,700 samples/s), window 12M, min 2M
  labels before training (~2.5 h), publish every 5,000 steps, snapshot every 50k
  (`sp/nets/sp_step*.pt`); baseline yardstick (first 20,480) 54.40% / 0.094.
  `sp/controller.py` = `loop/controller.py` renamed (sp_actor_*, sp_learner,
  sp_eval; reserve 2 GPUs while others are active, all 12 when alone, cancels one
  actor per poll while anyone waits); strength check every 3 h, `sp/eval.sh`
  (snapshot fused vs cf6m_swa_fused, 200 games at 800 nodes, run_engine_bot_graph2)
  into `sp/evals.txt`. Started 2:48 pm: controller 5183, learner 5184, actors from
  5185. Status `ssh teach chessbot/sp/status.sh`; stop `echo stop >
  ~/chessbot/sp/STOP` ("keep-learner" spares the learner).
  **Result: it made the net weaker, steadily; stopped by Jimmy Dec 1, 9:22 am**
  at learner step 215,500 (13.8M labels, reuse 8). Strength vs cf6m_swa, 200 games
  at 800 nodes: **step 50k −63 (−88 to −39), 100k −67 (−97 to −38), 200k −85
  (−112 to −59)**. Yardstick (first 20,480) top move / value error: start 54.40% /
  0.094; 5k 54.02 / 0.118 (the value jumped at once); 50k 53.57 / 0.115; 100k
  53.31 / 0.120; 200k 53.12 / 0.132. Policy KL to the 800-sim visits fell 0.130 →
  0.102 and value MSE vs the search stayed ~0.013, so it learned its labels; the
  labels themselves pulled it down, as in both Gumbel runs. So 800 sims instead of
  32 did not fix it: the common factor left is the value learnt only from its own
  search (no outside anchor) and BT4-stream positions instead of its own games.
  Kept: `sp/nets/sp_step{50,100,150,200}000.pt`, `sp_latest.pt`; `sp/labels/`
  (2.1 GB of scratch labels) still on the cluster.
- **Gate evolution fitted to BT4** (Jimmy, Dec 1; job 5238, `evolve_bt4.sh`, coral08):
  `evolve_gates_cf.py --pool bt4 --gens 1000`: target tanh(score / 2110) (the BT4
  head's own scale) on `nnue/data/val_aug23.txt` (test80-2023-08-aug, never in the
  BT4 head's stream) + `gate_bt4_jul22.txt`; first 50,000 of val_aug23 held out as a
  BT4 test never selected on; train 1.75M / validation 200k at random from the rest.
  Final report adds a "BT4 held-out" column beside SF19 held-out and the Lichess
  yardstick. The population is saved every 25 generations
  (`checkpoints/cf6m_evo_bt4_pop.pt`; resume with `--seed-from` that file and
  `--gen-offset N`). ~110 s a generation, so ~31 h: done ~Dec 2, 4-5 pm. Output
  `checkpoints/cf6m_evo_bt4.pt`, log `logs/evolve_bt4.out`. Smoke (30k positions,
  2 generations): winners end on the BT4 head (g6 = bt4 + ...), BT4 held-out MSE
  SF 0.0200 / BT4 0.0123 / evolved 0.0122. Expect the same "home ground" effect as
  the Lichess pool, mirrored: the BT4 head, which alone played −20 against cf6m_swa.
  **Result (finished Dec 2, ~11:45 am, 1,000 generations): home ground again.** Best
  val MSE 0.01341 by gen 50, 0.01339 from gen 300 to the end; after that only context
  bits drifted. Final MSE, val / BT4 held-out / SF19 held-out / Lichess yardstick: SF
  head 0.02057 / 0.01988 / 0.03882 / 0.03544; BT4 head 0.01355 / 0.01261 / 0.04502 /
  0.04648; softmax baseline = the BT4 head (0.01355 / 0.01261 / 0.04501 / 0.04646);
  **evolved #1 0.01340 / 0.01227 / 0.04585 / 0.05342** (#2, #3 the same within
  0.0012). So −2.7% against the BT4 head on BT4's own held-out positions, but +51% against
  the SF head on the yardstick (worse than the BT4 head alone, which played −20). Design
  #1: g1 = bt4+s(wdl), g2 = wdl+s(g1), g3 = g2+s(bt4), g4 = g1+s(g3), g6 = g4+s(sf)
  (all signed): the BT4 head with small corrections. Not matched (the yardstick predicts
  a loss, as the SF19 evolution's +56% did: −41). `checkpoints/cf6m_evo_bt4.pt`. With
  the SF19 and Lichess pools this closes the gate line: three pools, each fit its own
  source and none beat the SF head where it matters.
  **Matched anyway** (Jimmy, Dec 2): export `export_evo.py --evo
  checkpoints/cf6m_evo_bt4.pt --rank 1 --fused` → `checkpoints/cf6m_evoB1_fused.ts`
  (job 5267), then evolved #1 vs cf6m_swa_fused, 0.5 s a move, both on
  `run_engine_bot_graph2.sh`, 8 × 126 (jobs 5276-5283, coral08-11, started 1:22 pm;
  a first submission with `sbatch --export=ALL,...` was held by Slurm with "user env
  retrieval failed", so set env inside `--wrap` instead). Export check on 2,048
  yardstick positions: top move 100%, value mean |diff| 1.0e-3 but max 0.086 (the
  Lichess-evolved #2 export: max 1.4e-3). Half at
  **cpuct 2.0 both** (tag `evoB1c20_vs_swa`, seeds 1-4), half at **evolved 2.5, swa
  2.0** (`evoB1c25_vs_swa`, the same seeds 1-4, so the same openings).
  `cf_pair_match.sh` now takes `CPUCT_A` / `CPUCT_B` (env; unset = 2.5); old copy
  `cf_pair_match.sh.bak-2026-12-02` on the cluster. Status `ssh teach
  chessbot/match_status.sh evoB1c20_vs_swa` / `evoB1c25_vs_swa`.
  **Result (504 games each): both 2.0 +133 =211 −160, 47.3%, −19 (−42 to +4);
  evolved 2.5 / swa 2.0 +133 =207 −164, 46.9%, −21 (−45 to +2).** Weaker if
  anything, as the yardstick (+51%) predicted.
  **Why that export was off by 0.086 (found Dec 2):** evolve_gates_cf's `signals()`
  turns the WDL head into tanh(cp/400) from win − loss in float32 through a grid
  lookup. With b ≈ 18, win − loss is within float32 rounding of ±1 from about +4
  pawns on, so there the lookup is arbitrary (up to 0.25 off), while the export's
  log-space closed form is exact. Every WDL-reading evolved gate was trained on the
  rough values and played on the exact ones. Fixed for new work:
  `evolve_gates_cf.wdl_logits_to_value` (float64, the export's formula; matches it to
  1e-5 and the float64 lookup to 4e-5 where that is reliable), `signals(...,
  precise=True)`, and `export_evo.py` checks against it when the file says
  `wdl_map: logspace`. Old evolve files keep the old path.
- **Main net from Dec 2 (Jimmy): the SF19-eval gate, `cf6m_gate_eval_fused.ts`**
  (SF head + BT4 head, fitted to SF19's eval; +9 (−11 to +28) against cf6m_swa over
  714 games, so level within noise: chosen, not measured better). The bot is still
  offline.
  **Its cpuct tune** (Dec 2, ~11 pm): `cpuct_ctl.py` now takes several values with
  their own shard counts and `--net`, and submits nothing while another job of ours
  waits for a GPU (backup `cpuct_ctl.py.bak-2026-12-02`): job 5299, `cpuct_ctl.py
  2.0:16,3.0:8 gecpuct2 201 --net checkpoints/cf6m_gate_eval_fused.ts` (each value
  against 2.5, 126 games a shard, seeds from 201 for both values, so they share openings;
  ~2,000 games at 2.0, ~1,000 at 3.0), started after the WDL gate's training so its
  match gets GPUs first. Earlier tune of this net (Nov 27, `gecpuct`, seeds 1-4,
  504 games each): 1.5 −8 (−31 to +15), 2.0 +8 (−15 to +31). Status `ssh teach
  chessbot/cpuct_status.sh gecpuct2 "2.0 3.0"` (`cpuct_status.sh` now counts
  jobs named after the tag).
- **SF + WDL single gate** (Jimmy, Dec 2): the eval gate's recipe exactly, with the WDL
  head (`cf6m_wdlh_final.pt`, train_wdl_head_cf.py) in place of the BT4 head:
  `train_gate_cf.py --second wdl --target eval --ckpt checkpoints/cf6m_wdlh_final.pt
  --out checkpoints/cf6m_gate_wdl` (same 4M SF19 positions by the same seed, same
  180,813 held out, gate MLP 259 → 64 → 1, 6 epochs). The WDL value is taken in log
  space (above). It also saves `cf6m_gate_wdl_evo.pt`, the same gate as a one-gate
  evolve design (columns reordered; equal to 6e-8), which `export_evo.py` (now reads
  `hidden`) exports with its WDL inversion: `cf6m_gate_wdl_fused.ts`. Smoke check of
  the export: value max |diff| 6.7e-6, top move 100%. Job 5290 (log
  `logs/gate_wdl.out`), then the match vs cf6m_swa_fused at 2.5 both, 0.5 s a move,
  `run_engine_bot_graph2.sh`, 8 × 126 (jobs 5291-5298, tag `gatewdl_vs_swa`): `ssh
  teach chessbot/match_status.sh gatewdl_vs_swa`. Backups of the three scripts
  `*.bak-2026-12-02` on the cluster.
  **Fit (job 5290, 23:11):** SF19 held-out MSE vs SF19 eval: SF head 0.03882, WDL
  head 0.06210, best constant (w 0.144) 0.03847, **gate 0.03405 (−12.3%**, the BT4
  eval gate −5.1%); mean |error| 0.1307 → 0.1201. w mean 0.51, by material 2-10
  pieces 0.18, 11-20 0.43, 21-32 0.86: the WDL head in openings, the SF head in
  endgames (the BT4 gate the other way round). Export check: value max |diff|
  2.1e-4, top move 100%. **But on the Lichess yardstick** (first 50,000, CPU,
  `ts_yardstick.py N A.ts ...` on the cluster, the exports themselves): cf6m_swa
  MSE 0.02861 / mean |err| 0.0966, BT4 eval gate 0.03126 / 0.1008 (+9%; played +9),
  **WDL gate 0.04321 / 0.1428 (+51%)**: home ground again. The WDL head was
  trained on SF19 positions (with half the target the results), so a gate fitted
  to SF19's eval leans on it. Predicts a loss (evolved #2 +56% → −41, evoB1 +51%
  → −20). First 150 games: −35 (−80 to +9).
  **Result (Dec 3, all 8 shards): +246 =428 −334 over 1,008 games, 45.6%, −30 (−47
  to −14)**, as the yardstick predicted. No engine errors in the logs.
- **Eval gate cpuct tune, result (Dec 3, 5:37 am, all 24 shards, no engine errors):
  2.0 vs 2.5 +602 =876 −538 over 2,016 games, 51.6%, +11 (0 to +22); 3.0 vs 2.5
  +259 =450 −299 over 1,008, 48.0%, −14 (−30 to +2).** With Nov 27's 504 games at
  2.0: +751 =1,093 −676 over 2,520, 51.5%, +10 (0 to +21). The swa tune of Dec 1
  gave the same +8 for 2.0. Setting not yet changed (Jimmy's call).
- **Three value heads by piece count** (Jimmy, Dec 3): `train_bucket_heads_cf.py`,
  `bucket_heads.sh smoke|train`. Three copies of cf6m_swa's value head
  (`value_proj_b{0,1,2}` / `value_fc_b{0,1,2}`, 266,769 parameters each), one per
  bucket: <= 10 pieces, 11-20, 21+ (kings and pawns counted; yardstick shares 19.9% /
  37.6% / 42.6%); trunk, policy and original head frozen; each starts equal to the
  original, so any change is specialisation. Each position trains only its own head;
  MSE vs tanh(cp/400), lr 1e-4 warmup 1k cosine to 1e-5, 100k steps x 1,024. **Data:
  the original head's own mix**, evals_d22 : evals_new = 0.69 : 0.31 (cf6m's 200M :
  88.9M). Mac smokes (300 steps) first: evals_new alone improved its own tail 4% but
  made the yardstick's 21+ bucket worse (style, the home-ground effect); evals_d22
  alone at lr 3e-4 made everything slightly worse (noise on a head already at its
  optimum). So `data/evals_d22_third.bin` (every 3rd record of evals_d22 without the
  yardstick's 200k, 66.6M, 4.8 GB, md5 e7e64946c717..., Mac copy in `data/archive/`)
  was uploaded to the cluster (quota 35.9 -> 40.5 GB); the last 100k of each file are
  held out for choosing the best step, the yardstick is the honest score, per bucket.
  Also reported: mean |head_a - head_b| on positions with 10/11 and 20/21 pieces (a
  capture across a boundary switches heads, so disagreement is a jump in value the
  search sees). Export `chessformer_fast.py --buckets X.pt --fused` (all three heads
  run, `torch.where` on the planes' piece count; smoke check value 3.7e-6, top move
  100%). Run: job 5327, coral09, started Dec 3 ~1 pm, ~3.5 h, log
  `logs/bucket_heads.out`, then `checkpoints/cf6m_bucket_{best,final}.pt` and their
  `_fused.ts` (the job exports both). Step 0 yardstick 0.1044 (= cf6m_swa).
  **Result (finished Dec 3, ~3:10 pm, 8,700 positions/s; best = final, step 100k):
  almost nothing.** Mean |error| on all 200k of the yardstick, original -> bucket
  heads: all 0.1044 -> 0.1041 (-0.3%); <=10 0.1025 -> 0.1016 (-0.9%); 11-20 0.1198
  -> 0.1196; 21+ 0.0917 -> 0.0915. Held-out (training files' tails) 0.0900 -> 0.0897,
  <=10 0.0879 -> 0.0869. Gains were reached within 10-30k steps and then wandered by
  +-0.0003. Boundary disagreement stayed 0.010-0.016 (mean |head_a - head_b|, about
  4-6 cp near level), as large as the gain itself. Only the endgame head learned
  anything measurable, and little: one shared value head was not the bottleneck,
  the frozen trunk's features are. For scale: the Lichess-evolved gate #2 also had
  0.1041 and played -8 (-24 to +8), level. Exports `cf6m_bucket_{best,final}_fused.ts`
  (identical step), check value 3.3e-6, top move 100%.
  **Match: bucket vs the SF + BT4 eval gate, both cpuct 2.0** (Jimmy, Dec 3, 8:14 pm):
  `cf_pair_match.sh` with `LAUNCHER=./run_engine_bot_graph2.sh CPUCT_A=2.0
  CPUCT_B=2.0`, A = `cf6m_bucket_final_fused.ts`, B = `cf6m_gate_eval_fused.ts`,
  0.5 s a move, Slurm array job 5367 (`--array=1-8%4`, seeds 1-8 x 126, not
  coral08), logs `logs/bucket_vs_gate_sN.out`; `ssh teach chessbot/match_status.sh
  bucket_vs_gate`. First games normal, no engine errors.
  **Result (Dec 4, all 8 shards, no engine errors): +271 =432 −305 over 1,008 games,
  48.3%, −12 (−28 to +4)** against the eval gate: level to slightly worse.
  **A gate over the three bucket heads** (Jimmy, Dec 3; `train_bucket_gate_cf.py`, job
  5368): train_gate3_cf's Soft3 (mean trunk token + the three values -> softmax
  weights) fitted exactly as the SF + BT4 eval gate (same 4M SF19 positions and seed,
  same 180,813 held out, target SF19 tanh(cp/400), 6 epochs x 8,192, lr 3e-3 cosine).
  MSE / mean |error|, SF19 held-out | Lichess yardstick (all 200k): original head
  0.03882 / 0.1307 | 0.03544 / 0.1044; routed buckets 0.03868 / 0.1300 | 0.03544 /
  0.1041; **gate 0.03746 / 0.1273 | 0.03550 / 0.1051** (SF19 -3.5%, yardstick +0.2% MSE,
  +0.7% mean |error|: a mild home-ground lean, far smaller than the BT4 eval gate's
  +9% MSE on the first 50k, because the three heads are nearly the same). Its weights
  do not follow the buckets (23-32 pieces: 0.25 / 0.32 / 0.43 on the yardstick; 2-8:
  0.64 / 0.13 / 0.22), so it uses the heads as three opinions fitted to SF19, not as
  phase experts. `checkpoints/cf6m_bgate.pt`, export `chessformer_fast.py --bgate
  X.pt --fused` -> `cf6m_bgate_fused.ts` (value 3.3e-6, top move 100%).
  **Match vs the SF + BT4 eval gate, both cpuct 2.0** (Jimmy, Dec 3, 8:48 pm): as the
  bucket match, A = `cf6m_bgate_fused.ts`, array job 5373 (`--array=1-8%2`, seeds 1-8
  x 126, coral12 first), logs `logs/bgate_vs_gate_sN.out`; `ssh teach
  chessbot/match_status.sh bgate_vs_gate`. First games normal.
  **Result (Dec 4, all 8 shards, no engine errors): +270 =435 −303 over 1,008 games,
  48.4%, −11 (−28 to +5)**: the same as the hard switch. Neither bucket version beat
  the eval gate; the bot stays on it.
- **Leela Chess Zero on the cluster, and a match against the bot's net** (Jimmy, Dec 4).
  Lc0 has no Linux binaries, so it was built from source: `~/lc0/src` (tag v0.32.1,
  fd71a2d), `meson setup build/release --buildtype=release -Dcudnn=false
  -Dplain_cuda=true -Dnative_cuda=false -Dcc_cuda=86 -Dblas=false -Dopencl=false
  -Ddx=false -Donednn=false -Dgtest=false -Dnative_arch=false`, then `ninja`, with
  `/usr/local/cuda/bin` (CUDA 13.2) on PATH. This was done on wolf, takes 55 s, and
  produces the binary `~/lc0/src/build/release/lc0`. No GPU on wolf, hence
  `cc_cuda=86` rather than `native_cuda`. The net is the one Leela recommends for
  strong play (lczero.org bestnets, what they send to TCEC/CCC): **BT4-it332**
  (BT4-1024x15x32h-swa-6147500-policytune-332), `~/lc0/nets/BT4-it332.pb.gz`,
  383 MB, md5 a07e89a9bcb9…. The launcher is `run_engine_lc0.sh` (`LC0_NET`
  overrides the net). Lc0 picks `cuda-fp16` on the A4000. Mode commands such as
  `benchmark` must come before `--weights`, so call the binary directly for them.
  **Match:** `lc0_match.sh TAG SEED GAMES` plays the bot's setup
  (`run_engine_bot_graph2.sh`, `cf6m_gate_eval_fused.ts`, CPuct 2.0, one torch lane,
  CUDA graphs) against Lc0 with default settings and no tablebases. Both engines
  share one GPU and one thinks at a time. 0.5 s a move, 8 random opening plies,
  colour-swapped pairs, restart every pair, scored from Citrus's side.
  Controller `lc0_ctl.py TAG SEED0 SHARDS` follows cpuct_ctl.py's rules: it fills
  free GPUs, keeps 2 free while others are active, yields one shard per poll while
  anyone waits, never uses coral08, and stops on `~/chessbot/lc0_STOP`.
  Smoke test (job 5388, coral09, 2 games): clean, ~50 s a game.
  Run: controller job 5389, `lc0_ctl.py citrus_vs_lc0 1 8` (8 × 126 games, seeds 1-8,
  started Dec 4, 11:50 am). Logs `logs/citrus_vs_lc0_sN.out`, PGNs
  `data/citrus_vs_lc0_sN.pgn`. Check progress with `ssh teach chessbot/match_status.sh
  citrus_vs_lc0`.
  **Result (all 8 shards done Dec 4, 1:35 pm; no tracebacks): Citrus +175 =322 −511
  over 1,008 games, 33.3%, −120 (−139 to −103).** By colour: as White 47.7%
  (+147 =187 −170), as Black 18.9% (+28 =135 −341). The gauntlet showed the same
  colour gap (73% / 39%). Endings: checkmate 303 lost / 13 won, adjudicated 208 lost /
  162 won, threefold 232, insufficient material 48, fifty moves 30, move limit 11,
  stalemate 1. Lc0's nodes per move were not logged.
- **King-zone value heads** (Jimmy, Dec 8; tests on the cluster): the bucket-head
  idea with a different router. Three heads, positions split into thirds by a
  king-zone balance from `kzone.py`, computed from the input planes:
  score = log((mine + 1) / (theirs + 1) near my king) − log((theirs + 1) / (mine + 1)
  near their king). Material is P1 N3 B3 R5 Q9 in the n × n block around each king.
  `train_bucket_heads_cf.py` gained `--router pieces|kzone|random` and `--kzone-n N`
  (backup `.bak-2026-12-08` on the cluster). For kzone and random, the edges are the
  1/3 and 2/3 quantiles of 200k training positions. The report now gives per-bucket
  bias, and boundary disagreement on the 5% of positions nearest each edge. Hand
  checks of the score passed (+1.386, −1.386 with Black to move, 0, −0.916).
  Four runs, each 40k steps × 1,024 at lr 1e-4 cosine to 1e-5, from cf6m_swa, same
  data mix as the Dec 3 run:
  - `kz5` (n = 5), job 5543;
  - `kz3` (n = 3), job 5544;
  - `rnd3` (random split, the control: what three heads on thirds give with no
    meaning to the split), job 5545;
  - `pc40` (the piece-count router again on the same schedule), job 5546.
  Logs `logs/bucket_heads_{kz5,kz3,rnd3,pc40}.out`, outputs
  `checkpoints/cf6m_{kz5,...}_{best,final}.pt`.
  Plus `kzone_switch.py` (job 5541, `logs/kzone_switch.out`): over positions from
  match games, how often each router puts a position's legal moves into different
  buckets, and how often the bucket changes from ply t to t+2.
  Step 0, kz5 edges −0.383 / 0.288, yardstick shares 35.5 / 30.6 / 33.9%. The
  original head's error by bucket is 0.116 / 0.087 / 0.108, but its bias is only
  −0.0005 / −0.0001 / −0.0001: it is not systematically off in any king-safety
  third.
  **Result (Dec 8, all four done, no errors): king-zone routing does nothing, the
  same as the random control.** Mean |error| on all 200k of the yardstick, original →
  routed heads at step 40k:
  - pc40 0.1044 → 0.1042, all of it from the ≤10 bucket (0.1025 → 0.1018);
  - rnd3 0.1044 → 0.1045;
  - kz3 0.1044 → 0.1044;
  - kz5 0.1044 → 0.1045.
  Held-out best: pc40 0.0906; kz3, kz5 and rnd3 0.0910, the step-0 value (no step
  improved on the original). Per-bucket biases only drifted by ±0.004. Boundary
  disagreement at 40k: kz 0.007 (pieces 0.009-0.011, random 0.006-0.007). The heads
  barely diverge, and where they do it is noise.
  **Switching (kzone_switch.py, 9,085 positions with all their moves from 378 match
  games):** share of positions whose legal moves land in more than one bucket /
  share of moves outside the majority bucket / bucket change from ply t to t+2:
  - pieces 5.3% / 0.5% / 2.4%;
  - kzone n=3 76.5% / 15.7% / 27.1%;
  - n=5 72.4% / 16.8% / 28.2%;
  - n=7 73.3% / 15.9% / 28.1%;
  - random 97.6% / 53.0% / 66.4%.
  So king-zone routing would put sibling moves under different heads in about three
  positions out of four. Any head disagreement becomes noise in the search's move
  comparisons, for no gain in accuracy.
  Not matched, because it is indistinguishable from the random control on the
  yardstick (Claude's recommendation; Jimmy's call). Nets
  `checkpoints/cf6m_{kz3,kz5,rnd3,pc40}_{best,final}.pt` on the cluster; no exports.
- **Attack-value router** (Jimmy, Dec 8, a refinement of the king zone):
  `kzone.attack_score(x, n)` (router `attack` in `train_bucket_heads_cf.py` and
  `kzone_switch.py`). Each side gets a coverage map over the squares it attacks:
  - Each attacked square counts the attacker's value: P1, N3, B3, R5, Q9. Kings are
    not counted as attackers.
  - Sliders see through pawns of either colour, but each pawn crossed halves what
    lies beyond it (`ATTACK_PAWN` 0.5). Any other piece stops the ray, and the
    square it stands on still counts.
  - Each covered square is weighted by 2^−d, where d is its Chebyshev distance
    from the defending king, for d ≤ n//2.
  - The score is log1p(mine on their king) − log1p(theirs on mine). Buckets are
    split at the 1/3 and 2/3 quantiles.

  `attack_check.py` (job 5563) compares it against python-chess attackers at pawn
  factors 0, 0.5 and 1 and n = 3, 5 and 7, on 600 positions: **PASS, worst |diff| 0**.

  Switching rates, measured as in the king-zone test (split / minority / change):
  - n=3: 80.3% / 19.9% / 31.0%
  - n=5: 75.5% / 19.3% / 29.5%
  - n=7: 73.2% / 19.0% / 28.9%

  These are worse than the king-zone router's.

  Heads were trained as kz5 (40k steps, job 5564). **Null, like kzone and the
  random control.** Yardstick all 200k, mean |error| at 40k:
  - att5: 0.1044 → 0.1044
  - att3: 0.1044 → 0.1044

  The best held-out step was step 0 for both (0.0910). Per-bucket biases started
  within ±0.003 and drifted ±0.004. Boundary disagreement at 40k was ~0.007.
  Not matched. `checkpoints/cf6m_att{3,5}_{best,final}.pt`.
- **The value-error head as an uncertainty signal for cpuct** (Jimmy, Dec 8).
  cf6m's auxiliary `val_err_fc` was trained on (v − tanh(cp/400))², detached from
  the trunk. `err_probe.py` (job 5566) scored cf6m_swa's prediction against the
  actual squared error on 50k yardstick positions:
  - mean predicted 0.0296 against actual 0.0286; 9.8% of predictions are negative
  - **Pearson 0.475, Spearman 0.622**; for comparison, |v| alone ranks the error
    at only 0.110
  - by decile of prediction, mean |v − t| rises from 0.022 to 0.312, and predicted
    tracks actual in every decile
  - median prediction 0.00938

  So the head does know where the value is unreliable.

  **UncPower**: `v2cpp_unc/` on the cluster (a copy of `v2cpp_graph2` with
  `net.h`, `mcts.h` and `main.cpp` patched; launcher `run_engine_unc.sh`, CUDA
  graphs on).
  - Each expanded node stores cscale = clamp((err / UncRef)^(UncPower/2),
    UncMin, UncMax). It is held as a uint16 ×1024 in the Node padding, so the
    node stays 32 bytes, and it is kept in the cache entry.
  - The node's children are selected with c_puct × cscale.
  - UCI options `UncPower` (0), `UncRef` (0.00938), `UncMin` (0.5), `UncMax`
    (2.0). Exponent 1/2 because err is a squared error.
  - Only in the `run_lanes` path, which `Backend=torch` uses.
  - The net needs a third output: `chessformer_fast.py --gate X.pt --fused
    --with-err` → `checkpoints/cf6m_gate_eval_fused_err.ts`. Its error output
    matches Python within 1e-6, and the policy and value are unchanged.

  Smoke test (`unc_smoke.py`, job 5568, 16 positions × 4,000 nodes): with
  UncPower 0, the new binary and net give results identical to graph2 on 16/16
  positions. At power 0.5 and 1 the same move is chosen 16/16; the mean factor
  per search is 0.8-1.35.

  Matches: `unc_match.sh POWER SEED GAMES [TAG]` plays the bot's net and settings
  (CPuct 2.0, 0.5 s a move) against itself with UncPower 0. They are run by
  `unc_ctl.py 0.5:8,1.0:8 unc 1` (job 5569, cpuct_ctl's rules, stop file
  `~/chessbot/unc_STOP`), 8 × 126 games per power. Status:
  `ssh teach chessbot/match_status.sh unc_0.5` (or `unc_1.0`).
  **Result (Dec 9, 1:55 am, all 16 shards, no engine errors), each against
  UncPower 0:**
  - 0.5: +272 =458 −278 over 1,008 games, 49.7%, −2 (−18 to +14)
  - 1.0: +272 =418 −318 over 1,008 games, 47.7%, −16 (−32 to +1)

  Neutral at 0.5 and slightly worse at 1.0: widening the search where the head
  predicts error does not help. A caveat: in the gate export, the error head
  predicts the SF head's error, not that of the gated mix the search uses. The
  bot is unchanged.
  **Negative powers** (Jimmy, Dec 9), so the search narrows where the net is unsure
  and widens where it is confident: `unc_ctl.py -0.5:8,-1.0:8 unc 1` (job 5586,
  shards from 5587, the same seeds and openings as the positive runs).
  **Stopped by Jimmy at ~345 games each (Dec 9, 9:55 am), clearly worse:**
  - −0.5: +82 =130 −134, 42.5%, −53 (−82 to −24)
  - −1.0: +65 =142 −141, 39.1%, −77 (−106 to −49)

  Over the whole range, then, −77, −53, 0, −2 (+0.5), −16 (+1.0): uniform cpuct
  is best. Scaling it by the error head only hurts, and narrowing it hurts most.
  UncPower stays 0; `v2cpp_unc/` is kept but not used.
  **Matched anyway** (Jimmy, Dec 9: "why not"): the attack-routed heads (att3, att5)
  against cf6m_swa_fused, both cpuct 2.0, 0.5 s a move, `run_engine_bot_graph2.sh`,
  8 × 126 each.
  - Export: `chessformer_fast.py --buckets` now reads the checkpoint's `router` /
    `kzone_n`. For kzone or attack it builds `RoutedBucketFastChessFormer`, which
    computes `kzone.score` from the planes inside the net, in float32. Backup
    `.bak-2026-12-09` on the cluster.
  - Job 5597 wrote `checkpoints/cf6m_att{3,5}_final_fused.ts`. Its check on 4,096
    positions: value max |diff| 5e-6, top move 100%. The bucket value differs from
    the original head by a mean of 0.005.
  - Controllers 5598 and 5599 run `match_ctl.py` (it now skips coral08; backup
    `.bak-2026-12-09`), tags `att3_vs_swa` and `att5_vs_swa`. Status:
    `ssh teach chessbot/match_status.sh att3_vs_swa`.

  **Result (Dec 9, all 16 shards, no engine errors), each against cf6m_swa:**
  - att3: +254 =450 −304 over 1,008 games, 47.5%, −17 (−33 to −1)
  - att5: +235 =458 −315 over 1,008 games, 46.0%, −28 (−44 to −12)

  Both slightly worse, though the yardstick was identical (0.1044). The likely cost
  is the switching: sibling moves land under different heads in ~3 positions of 4,
  so small head disagreements (~0.005) become noise in the search's move
  comparisons. That fits, but is not proven: the piece-count buckets, which rarely
  switch, played −12 (−28 to +4), though against the eval gate rather than swa.
  This closes the routed-head line.
- **The bot on two GPUs** (Jimmy, Dec 9). `v2cpp_2gpu/` on the cluster (copy of
  `v2cpp_graph2` with the Mac's new `net.h`; launcher `run_engine_bot_2gpu.sh`, CUDA
  graphs on). A torch lane may name its GPU, `torch@N:48`. A lane on a GPU other
  than the net's loads its own copy of the net there, in float16 as the first, and
  records its own CUDA graph. Plain `torch` lanes are unchanged: they share the
  net's module, the same code path as graph2.
  - Backends: `cuda2` = `torch@0:48,torch@1:48`, and `cuda2x2` = two lanes on each
    GPU. Both are added to the UCI `Backend` combo, since python-chess and
    lichess-bot reject values not listed there.
  - Mac `v2cpp/net.h` and `main.cpp` are patched the same way (backups
    `*.bak-2026-12-09`).

  Speed (`gpu2_speed.py`, coral09, eval gate, 2 s a move over 24 positions of one
  game, the engine's own `nps`, which excludes the carried-over tree), median nodes/s:

  | backend | nodes/s | vs `torch` | GPUs busy |
  |---|---|---|---|
  | `torch` | 21,600 | 1.00x | 65% |
  | `torch+torch` | 25,600 | 1.19x | 81% |
  | **`cuda2`** | **34,100** | **1.58x** | 56% / 52% |
  | `cuda2x2` | 37,400 | 1.73x | 62% / 59% |

  The same move was chosen in all 24 positions by all four. Short of 2x because the
  one search thread now limits: each GPU is idle almost half the time. More would
  need a multi-threaded search.

  Strength test, each against the bot's setup (`torch`), same binary, eval gate,
  both cpuct 2.0, 0.5 s a move, a whole 2-GPU node a shard:
  - `match_ctl.py` and `cf_pair_match.sh` gained `--gpus`, `--backend-a/b` and
    `--launcher` (`BACKEND_A/B` env); backups `.bak-2026-12-09b` / `.bak-2026-12-09`.
  - Controllers 5619 (`g2_vs_g1`, cuda2, 8 × 126) and 5620 (`g2x2_vs_g1`, cuda2x2,
    4 × 126), started Dec 9, 8:29 pm.
  - Status: `ssh teach chessbot/match_status.sh g2_vs_g1`.
  - Smoke (2 games): clean.

  **Result (Dec 10, all shards, no engine errors), each against one lane:**
  - `cuda2`: +375 =431 −202 over 1,008 games, 58.6%, **+60 (+44 to +77)**
  - `cuda2x2`: +179 =214 −111 over 504 games, 56.7%, +47 (+24 to +70)

  `cuda2x2`'s extra 10% of nodes did not pay for its four batches in flight (192
  leaves under virtual loss): `cuda2` is the one to use.
  Pondering check (`gpu2_ponder_check.sh`, coral10): three `go ponder` →
  `ponderhit` cycles, tree carried over (77,663 and 135,320 simulations), 48-49k
  nodes/s.

  **Deployed (Jimmy: yes), Dec 10, ~10 pm.** `~/lichess-bot/config_2gpu.yml` = the
  live `config.yml` with only `name: "run_engine_bot_2gpu.sh"` and `Backend:
  "cuda2"` changed (`config.yml` itself untouched; backup `config.yml.bak-2026-12-10`).
  New bot job 5680 (`--gres=gpu:2 -c 6 --mem=32G`, 7 days, `lichess-bot.py --config
  config_2gpu.yml`, log `~/lichess-bot/logs/bot_gate_eval_2gpu.out`) queued
  `afterany:5385`, with `bot_stop.sh 5385 23:59` (job 5681) to end 5385 between
  games. It holds a whole node, two of the partition's 12 GPUs. To go back to one
  GPU, start the bot without `--config` (plain `config.yml`) on `--gres=gpu:1 -c 4`.
- **Quiescence again** (Jimmy, Dec 10). Python has had `quiescence.py` (negamax
  over captures with stand pat, in check every reply) since Sep, off by default; the
  C++ engine never had it.
  - **Static probe** (`qsearch_probe.py`, job 5682, cf6m_swa.pt, first 50k of the
    yardstick, value vs SF d22 tanh(cp/400)). 52% of positions have a tactical move,
    7.3% are in check.

    | | MSE | mean abs err | extra evals per position | value changed |
    |---|---|---|---|---|
    | raw net | 0.02861 | 0.0966 | — | — |
    | depth 1 | 0.02699 (−5.7%) | 0.0936 | 0.93 | 19.2% |
    | depth 2 | 0.02665 (−6.9%) | 0.0925 | 2.33 | 16.6% |

    Where the value changed, it moved closer to Stockfish in 55.6% (depth 1) and
    61.3% (depth 2) of positions. The mean shift was +0.055 / +0.043, because the max
    over replies is optimistic. This is the biggest static gain of anything tried on
    the value (the gate and bucket heads moved it by under 1%). It still has to pay
    for its evaluations.
  - **C++ port, depth 1** (`v2cpp_q/`, launcher `run_engine_q.sh`, UCI `Quiesce` 0/1,
    lanes search only):
    - `board.h` gained `see`, `recapture_gain` and `tactical_moves`, rule for rule
      from quiescence.py.
    - In `mcts.h`, each new leaf's tactical replies go out in the same batch as the
      leaf (value only, no policy). The leaf's value is max(stand pat, −reply), or the
      best reply alone in check. Mates and draws on the board are scored exactly.
    - The cache stores quiescence values and is claimed under its own key (`|q1`).
    - The root is evaluated raw.
    - `v2cpp qcheck FILE` + `qcheck.py`: tactical moves and SEE identical to Python
      on 20,000 yardstick positions (2,834 in check, 36,068 moves): PASS.
    - `q_engine_check.py` (job 5688): with Quiesce 0 it is identical to the bot's
      binary (move, score, nodes, 24/24 at 3,000 nodes).
    - At 2 s a move, Quiesce 1 searches at 0.65x the nodes/s of Quiesce 0.
  - Match tools: `cf_pair_match.sh` takes `OPT_A` / `OPT_B` and `match_ctl.py` takes
    `--opt-a/--opt-b` (backups `.bak-2026-12-10`). Smoke match job 5689 (2 games);
    then Quiesce 1 vs 0 in the bot's setup (gate, cpuct 2.0, one lane, 0.5 s).
- **Optimal Brain Damage for generalization** (Jimmy, Dec 10; `obd_cf.py`). From
  cf6m_swa, prune a fraction of every play-path Linear layer's weights per layer (not
  the aux heads, biases, norms or position tables; 3.61M prunable weights in 40
  layers). The score is OBD (½ F w², empirical Fisher of the training loss over 8,192
  positions), magnitude, or none. Then fine-tune with the mask held at zero:
  - 30k steps × 1,024 on evals_d22_third + evals_new (0.69 : 0.31);
  - lr 5e-5 warmup 500, cosine to 1e-6, AdamW wd 1e-4.

  Reported every 5k steps: yardstick (all 200k) and 200k seen training records, top
  move and mean abs value error, and the gap. Only `_final.pt` is saved; nothing is
  selected on the yardstick.

  The control is the same fine-tune unpruned, since the fine-tune alone moves the
  yardstick. Gains are measured against it, not against cf6m_swa.

  Smoke (300 steps): exactly 30% zeroed and still zero after the fine-tune; value
  error 0.088 → 0.139 when pruned, 0.109 after 300 steps; top move barely moved
  (55.1 → 54.5%).

  Runs (Dec 10, ~10:15 pm, ~3 h each):

  | job | run |
  |---|---|
  | 5684 | `ctl` (none) |
  | 5685 | `obd30` |
  | 5686 | `mag30` |
  | 5687 | `obd50` |

  Logs `logs/obd_{ctl,obd30,mag30,obd50}.out`; checkpoints
  `checkpoints/cf6m_{ctl,...}_final.pt`. Caveat: the bot plays the gate (cf6m trunk +
  SF + BT4 heads); a gain here would mean refitting the gate on the pruned trunk.

  **Result (Dec 11, all four at 30k steps): no generalization gain; pruning only
  costs.** Yardstick (all 200k) top move / value error, seen 200k the same, and the
  gap (seen − yardstick):

  | run | yardstick | seen | gap top / err |
  |---|---|---|---|
  | cf6m_swa (start) | 56.25% / 0.1046 | 57.33% / 0.0912 | 1.08 / 0.0134 |
  | ctl | 56.18 / 0.1048 | 57.30 / 0.0913 | 1.12 / 0.0135 |
  | obd30 | 56.00 / 0.1068 | 57.03 / 0.0934 | 1.03 / 0.0134 |
  | mag30 | 55.89 / 0.1091 | 56.85 / 0.0955 | 0.96 / 0.0136 |
  | obd50 | 55.22 / 0.1128 | 56.10 / 0.0989 | 0.88 / 0.0140 |

  The value-error gap is the same ~0.0135 in every run, and the smaller top-move gap
  comes from the seen score falling more than the yardstick's (lost capacity, not
  better generalization). OBD beats magnitude at 30% (0.1068 vs 0.1091; just after
  pruning 0.1371 vs 0.2274), as with l10h5 on Nov 16. The unpruned fine-tune itself
  changed nothing. Consistent with fit_gap (Oct 29): the seen/unseen gap here is not
  memorisation, so there is nothing for pruning to remove. Not matched.
  Quiescence smoke (job 5689, 2 games): clean, =2. **Quiesce 1 vs 0 match** (Dec 11,
  9:05 am): controller job 5789, `match_ctl.py` with `--launcher ./run_engine_q.sh
  --opt-a Quiesce=1 --opt-b Quiesce=0`, eval gate both sides, cpuct 2.0, one torch
  lane, 0.5 s a move, 8 × 126 (seeds 1-8); `ssh teach chessbot/match_status.sh
  q1_vs_q0`.
  **Result: stopped at 240 games, +46 =92 −102, 38.3%, −83 (−118 to −48).** Seeds 4
  and 5 were cut short (I cancelled their shards for GPU room). Exact quiescence
  costs 35% of the nodes, and that outweighs its better values.
- **Making quiescence cheaper** (Jimmy, Dec 11: "make it 100 times faster, or prove
  it is maxed out").
  - **Ceiling first:** Quiesce 1 vs 0 at **equal nodes**, 10,000 a move (what exact
    quiescence would be worth if it were free, so the most any faster version can
    gain). `cf_pair_match.sh` takes `NODES` and `match_ctl.py` takes `--nodes`
    (backups `.bak-2026-12-11`); tag `q1n_vs_q0`, shards 5800-5803 (controller 5799
    cancelled after 4 shards, so 504 games). **Result: +157 =218 −129 over 504 games,
    52.8%, +19 (−3 to +42).** So free exact quiescence is worth about +19 at most,
    and that bounds what any faster version can buy.
  - **Data** (`qhead_cf.py gen`, `qhead.sh full`, job 5797): for 1.5M evals_new
    records, every legal capture (every legal move in check) is evaluated exactly by
    the bot's net (`cf6m_gate_eval_fused.ts`): 1.17M parents, 3.02M moves
    (`data/qhead/train0.npz`). Yardstick set: the first 50,000 of the valtail, 43k
    parents, 119k moves (`data/qhead/val.npz`). Value MSE against SF d22
    tanh(cp/400), all 50,000:
    - raw: 0.03127
    - exact, quiescence.py's SEE top-4 moves: 0.02974
    - exact, all captures / evasions: 0.02947 (−5.8%)

    So the engine needs no SEE; all captures is as good.
  - **Zero-cost: a capture-value head.** `QHead` (103k parameters, frozen trunk,
    attention over square pairs like the policy head, `qhead_cf.py train`) predicts
    −v(child) for every move in the same pass. That is action-value prediction, as
    in searchless chess (Ruoss et al. 2024); using it in place of quiescence's extra
    evaluations is ours. 30k steps × 512: against the exact child values MSE 0.0163,
    |err| 0.078, r 0.967. **Too rough:** the max over noisy predictions is worse than
    raw (0.03150). Fitted shrinkage (`qhead_cf.py shrink`: v + a·relu(maxQ − v − τ),
    in check v + b(maxQ − v); fitted on even parents, tested on odd ones; a 1.0,
    τ +0.12, b 0.30) keeps **15.7%** of exact quiescence's gain. Head error
    variance (0.016) is ~9× the whole gain (0.0018).
  - **Screen: the head picks, the net checks** (`qhead_cf.py screen`, job 5804):
    exact-evaluate only the head's top capture, and only when it predicts
    Q > v + τ. Extra positions a leaf (exact all-captures needs 2.37):
    - τ −0.10: 0.443, MSE 0.02945 (all the gain);
    - τ 0: 0.252, 0.02966 (89%);
    - τ +0.10: 0.109, 0.02978 (83%).

    So 10-20× fewer evaluations for most of the gain. In the engine the check would
    have to go into a later batch (the head's answer comes back with the leaf): not
    built.
  - Engine support for the head (built, not yet run): `v2cpp_qh/` (`Quiesce=2` reads
    the net's third output in `priors_on_device`), launcher `run_engine_qh.sh`,
    export `chessformer_fast.py --qhead HEAD.pt --fused`, check `v2cpp qeval` +
    `qeval_check.py`.
  - **Larger heads** (R 32, dk 32, h 256, 600k parameters, 5.8× the first; jobs 5806
    plain, 5807 `--w-near 3`, which weights moves near or above the stand pat ×3):
    MSE against the exact child values 0.0156 / 0.0165 (first head 0.0160), so
    capacity barely helps. Gain kept after shrinkage: 21.0% / 13.8%.
  - **What the head costs** (`qhead_bench.py`, job 5809, coral11, A4000):
    - Forward pass, batch 48, CUDA graph: gate 3.504 ms, gate + head 3.716 ms
      (+6.1%). The extra gather is 0.05 ms even as a separate call.
    - Engine nodes/s, one torch lane, 2 s a move, 24 positions, two alternating
      runs, relative to Quiesce 0 on the plain gate (20,153):
      - Quiesce 0 on the head net: 0.945
      - Quiesce 2 (head): 1.048. Its tree differs, so ±5% is noise here.
      - Quiesce 1 (exact): 0.618
    - So the head costs ~5-6% of the nodes, against 38% for exact quiescence:
      about 7× cheaper, not 100×.
    - Engine check (`qeval_check.py`, 4,800 positions): raw values identical to
      5e-7. Quiescence values mean |diff| 6e-6, max 3.7e-3 (above the script's
      2e-3 bar, so it printed FAIL; consistent with float16 rounding on a few
      positions, not a wrong move set).
  - **Conclusion: not worth more work** (Claude's recommendation). The ceiling is
    +19 (−3 to +42). The zero-cost head keeps ~20% of the accuracy gain (≈ +4 Elo)
    and costs ~5% of the nodes (a few Elo), so it nets about zero. The screen keeps
    83-89% for 10-20× fewer evaluations; built in the engine (deferred evaluation in
    a later batch), its best case is perhaps +10, which would take ~2,000+ games to
    see. Not matched. Nets `checkpoints/cf6m_qhead{,_big,_bigw}.pt`, export
    `checkpoints/cf6m_qhead_fused.ts`.
- **Engine speed: where the time goes, and Inductor kernels in the engine** (Dec 14,
  Claude, during Jimmy's finals: "make the bot stronger, just keep going").
  - **Bottleneck = the GPU's forward pass, not the search thread.** `v2cpp tree`
    on `data/bench40.fen` (40 positions from g2_vs_g1 games, 20,000 sims each, eval
    gate, graphs; `prof_tree.sh BINARY BACKEND SIMS TAG`): `torch` 19,400-19,500
    sims/s, lane busy 89%; `cuda2` 36,400-36,800, lanes 78-89% busy; the search
    thread spends 10-18% of its time collecting leaves (5 µs a leaf). So more lanes
    or a faster search thread buy little; a faster pass buys nodes directly.
  - **Profile of one pass** (`fast_bench.py --profile`, TorchScript + CUDA graph,
    batch 48, A4000): 3.36 ms of GPU work: strided copies 1.1 ms (33%, ~83 a pass,
    the permutes around the Shaw relative-position einsums), GEMMs ~1.25 ms,
    fused add/mul 0.3, softmax 0.13. The FLOPs alone would take ~0.3 ms: ~10% of
    peak.
  - **Same net, other compilers** (`fast_bench.py`, ms a pass at batch 48):
    TorchScript + graph 3.2-3.28; eager + graph 3.6-3.7; `torch.compile` + graph
    2.51 (max-autotune 2.49); AOTInductor alone 2.83; **AOTInductor + graph 2.58**.
    The AOTI runner cannot be captured in the engine's strict (thread-local) mode
    ("operation not permitted when stream is capturing") but captures fine in
    *relaxed* mode (`aoti_graph.py`). Run one variant per process: several in one
    gave "illegal memory access".
  - **In the engine: `v2cpp_aoti/`** (copy of `v2cpp_2gpu` with `net.h` patched; the
    Mac's `v2cpp/` is not), launcher `run_engine_bot_aoti.sh` (`V2CPP_AOTI=1`,
    graphs on). Every torch lane loads `X.pt2` beside the `X.ts` given as Checkpoint
    with `torch::inductor::AOTIModelPackageLoader` on its own GPU, and records it in
    its CUDA graph with `cudaStreamCaptureModeRelaxed`; without a graph it pads to
    the fixed batch. `export_aoti.py --gate checkpoints/cf6m_gate_eval.pt --like
    checkpoints/cf6m_gate_eval_fused.ts` writes `cf6m_gate_eval_fused.pt2` (batch 48,
    float16; against the .ts on 4,080 positions: value max |diff| 6.6e-3, same top
    move 99.66%, i.e. float16 rounding of different kernels).
    **Engine, `prof_tree` at 20,000 sims: `torch` 19,409 → 23,045 sims/s (1.19x),
    lane 12,198 → 14,473 positions/s; `cuda2` 36,414 → 44,382 (1.22x).**
  - **Priors inside the graph** (`v2cpp_fg/`, `V2CPP_FULL_GRAPH`): pinned input
    buffers, the legal-move gather and softmax recorded after the pass, one copy
    back. 23,756 → 23,996 sims/s (+1%), same move 40/40: not worth keeping; the
    per-call overhead outside the pass is already small.
  - **Width costs** (`width_bench.py`, random weights, fused TS + graph, batch 48;
    layers / d_model / ff): cf6m 8/256/256 3.16 ms; 8/256/**1024** 3.82 (+21%,
    8.6M parameters); 8/384/384 5.04; 8/512/512 7.13; 12/256/256 4.79; 10/384/768
    6.91. A wider feed-forward is the cheap way to grow the net; wider attention or
    more layers are not.
  - **Match: AOTI engine vs the bot's engine**, same net, both `cuda2`, cpuct 2.0,
    0.5 s a move, 8 × 126 (`match_ctl.py ... --launcher ./run_engine_bot_aoti.sh
    --launcher-b ./run_engine_bot_2gpu.sh`; `--launcher-b` / `LAUNCHER_B` are new,
    backups `*.bak-2026-12-14`), controller job 6042, tag `aoti_vs_2gpu`; `ssh teach
    chessbot/match_status.sh aoti_vs_2gpu`. Expectation from ~1.2x nodes: ~+20-25.
  - **PolicyTemp** (`v2cpp_pt/` = v2cpp_aoti + a UCI option `PolicyTemp`, default
    1.0, priors = softmax(logits / T), run_lanes only; part of the cache key;
    launcher `run_engine_bot_pt.sh`). Lc0 plays with a policy temperature above 1;
    never tried here. `pt_smoke.py` (job 6056, 8 positions × 8,000 nodes): T 1.0
    identical to the AOTI engine (moves, scores, nodes); T 1.5 changes 2 of 8 moves.
    Match T 1.3 vs 1.0, both on `run_engine_bot_pt.sh`, `torch` (one GPU a shard),
    cpuct 2.0, 0.5 s a move, 8 × 126, tag `pt13_vs_pt10`.
  - **`match_ctl.py` had still excluded coral08** (the bot's node until Dec 10), so
    it avoided a free node and allowed the bot's; now `EXCLUDE = ("coral10",)`, and
    2-GPU shards ask for 4 cores (were 6, which fit no node while another user's
    CPU jobs filled them). Both controllers restarted (Dec 14, 4:40 pm): AOTI job
    6062 (seeds from 11; the 18 games of seeds 1-3 stay in the tally), PolicyTemp
    job 6064 (seeds from 1).
  - Another user then queued 61 jobs; no whole node came free, so the 2-GPU AOTI
    match never got past 18 games. At 6:17 pm both controllers were stopped (the
    three running PolicyTemp shards finish): **PolicyTemp 1.3 at 162 games −15 (−57
    to +26)**. Instead **AOTI vs the bot's engine on one GPU each** (`torch` both,
    1.19x nodes there against cuda2's 1.22x): controller job 6131, `match_ctl.py
    ... aoti1_vs_g1 --shards 10 --gpus 1 --launcher ./run_engine_bot_aoti.sh
    --launcher-b ./run_engine_bot_2gpu.sh`; `ssh teach chessbot/match_status.sh
    aoti1_vs_g1`. At 7:27 pm: 126 games, +44 =52 −30, 55.6%, +39 (−7 to +86);
    8:26 pm: 342 games, +110 =148 −84, 53.8%, **+26 (−1 to +54)**.
    PolicyTemp final: **128 games, +38 =44 −46, 46.9%, −22 (−71 to +27)**, leaning
    worse; dropped. (Restarting its controller reran seeds 1-2 into the same log
    names, so ~35 earlier games were overwritten: give a restarted controller new
    seeds.) Pondering check of the AOTI engine queued: `aoti_ponder_check.sh` (copy
    of gpu2_ponder_check.sh), job 6136, `logs/aoti_ponder_check.out`.
    **9:26 pm: 580 games, +178 =262 −140, 53.3%, +23 (+2 to +44)**, no tracebacks.
    Pondering (cuda2, coral13): three ponder → ponderhit cycles clean, 130-135k
    simulations carried over each time, 42-55k nodes/s (2-GPU engine: 48-49k).
  - **Bot switched to the AOTI engine** (Claude, under Jimmy's "do whatever you
    want"): `~/lichess-bot/config_aoti.yml` = `config_2gpu.yml` with only `name:
    "run_engine_bot_aoti.sh"` (same net, cuda2, cpuct 2.0; `config_2gpu.yml`
    untouched for going back). New bot job 6160 (`--gres=gpu:2 -c 6 --mem=32G`, 7
    days, log `~/lichess-bot/logs/bot_gate_eval_aoti.out`) queued `afterany:5680`;
    `bot_stop.sh 5680 23:59` (job 6161) ends 5680 between games. To go back: start
    the bot with `--config config_2gpu.yml`. **Handed over Dec 14, 9:26 pm**,
    between games (after StSp8H5y); the log shows the gate net loaded on lanes
    torch@0, torch@1.
  - **AOTI match final** (stopped at 9:40 pm, decided): **594 games, +184 =267 −143,
    53.5%, +24 (+3 to +45)** for the AOTI engine against the bot's, one GPU each.
- **Wider feed-forward, function-preserving** (Claude, Dec 14). `widen_cf.py --ckpt
  checkpoints/cf6m_swa.pt --d-ff 1024 --out checkpoints/cf6m_ff1024_init.pt`: each
  block's FFN 256 → 1024 hidden units, new input weights drawn at the old ones'
  std, new biases 0, new output weights exactly 0 (Net2Net), so it starts as
  cf6m_swa: max |policy|, |value| diff 0 on 2,048 positions; 5.45M → 8.60M
  parameters. `train_v2.py` and `search_v2.py` now read and save `d_ff` (default
  256; backups `*.bak-2026-12-14` on the cluster); other loaders
  (`train_gate_cf.load_two_head`, `--buckets` exports) still assume 256.
  Forward pass +21% (width_bench), so it must gain more than ~15 Elo of nodes.
  Run: job 6164, coral13, `ddp_train.sh --init checkpoints/cf6m_ff1024_init.pt
  --data data/evals_d22_third.bin --extra data/evals_new.bin --extra-frac 0.31`
  (cf6m's 0.69 : 0.31 mix) `--val data/evals_d22_valtail.bin --batch 512` (× 2
  GPUs) `--steps 300000 --lr 2e-4 --warmup 2000`, cosine to 1e-5, copies every
  50k, `--ddp-bf16`; ~4.9 steps/s (~5,000 positions/s), ~17 h, ends ~3 pm Dec 15;
  3.2 passes over d22_third, ~1.1 over evals_new. Log `logs/cf6m_ff1024.out`,
  then `checkpoints/cf6m_ff1024_*`. **Progress (Dec 15, 4 am, step 111,900, 1.19 passes over
  d22_third, lr 1.43e-4):** log validation 54.5% / 0.0923 (best), 54.6-54.8% / 0.092-0.093 from
  0.7 passes on; cf6m's own final log was 54.5% / 0.0941, so the widened net is already
  ahead on value. After a dip to 53.8-54.0% / 0.096 in the first ~45k steps (the lr
  restart, as with cf6m_sf19). **10 am, step 212,600 (2.26 passes, lr 4.8e-5): 55.2% / 0.0888**, the
  best log validation of any net here. Export check on `cf6m_ff1024_step200000.pt` (`chessformer_fast.py --ckpt
  X --fused`, unchanged: it wraps each block's FFN whatever its width): policy within 2e-4,
  value 2e-6, top move 100% on 2,048 positions. Yardstick of that snapshot vs cf6m_swa and
  the eval gate: job 6346, `logs/ff1024_yard200k.out`.
  **Correction: the log comparison with cf6m was invalid.** `train_v2.assess` scores 20
  batches, so the log's validation set is the first 20 × batch records: 10,240 here (batch
  512), 20,480 in cf6m's run (batch 1,024). On the same first 50,000 yardstick positions
  (`ts_yardstick.py`, the exports): **cf6m_swa MSE 0.02861 / mean |err| 0.0966, ff1024 step
  200k 0.02921 / 0.0982 (slightly worse)**, eval gate 0.03126 / 0.1008. Compare nets only
  on identical positions. Confirmed (job ffyard2): first 10,240, cf6m_swa 0.0891 mean |err| vs ff1024 200k
  0.0903; first 20,480, 0.0943 vs 0.0958. cf6m's log 0.0941 was the 20,480 figure; on
  ff1024's 10,240 cf6m_swa scores 0.0891, the same as ff1024's best log (0.0882-0.0888). No unwidened control (GPUs scarce): an earlier
  lr-1e-4 restart of cf6m (cf6m_sf19) recovered to the start's yardstick, so a gain
  here beyond that is capacity. Compare on the yardstick, then in play against
  cf6m_swa (its own SF head; the gate's BT4 head and gate were fitted to the old
  trunk).
  **Finished Dec 15, ~2:30 pm** (300,000 steps, lr 1e-5; best = the last save,
  `cf6m_ff1024_best.pt`, log 55.2% / 0.0876 on its 10,240). **Yardstick, all 200k
  (`ts_yardstick.py`, the fused exports): cf6m_swa MSE 0.03544 / mean |err| 0.1046,
  ff1024 0.03483 / 0.1032 (−1.7% / −1.3%)**: the largest value gain on the yardstick
  of anything since cf6m (gates, bucket heads, OBD all ≤ 0.3%). At 200k steps it had
  been behind (above); the last third of the cosine did it. Exports
  `cf6m_ff1024_best_fused.ts` (check: policy 2.4e-4, value 4.8e-6, top move 100%) and
  `.pt2` (AOTI, against the .ts: value max 6.6e-3, top move 99.78%); `cf6m_swa_fused.pt2`
  made the same way (7.3e-3, 99.66%) so both play on the bot's engine.
  **Match ff1024 vs cf6m_swa** (Dec 15, 11:45 pm): `run_engine_bot_aoti.sh` both,
  `torch`, cpuct 2.0 both, 0.5 s a move, 8 × 126, controller job 6475, tag
  `ff1024_vs_swa`; `ssh teach chessbot/match_status.sh ff1024_vs_swa`. Equal time, so
  the 21% slower pass is charged.
  **Result: +258 =445 −305 over 1,008 games, 47.7%, −16 (−32 to −0)**, no engine
  errors. `ts_yardstick2.py` (top move = SF's, policy CE, value, by piece count; all
  200k) shows ff1024 better on every count and in every phase, but barely: top move
  56.25 → 56.39%, CE 1.2413 → 1.2363, value |err| ≤10 pieces 0.1026 → 0.1006, 11-20
  0.1200 → 0.1185, 21+ 0.0919 → 0.0909. **At equal nodes** (8,000 a move, no clock,
  `ff1024n_vs_swa`, controller 6485): **final, 504 games: +148 =206 −150, 49.8%, −1 (−25 to +22)**, level. So the net
  is no stronger per node, and slower. Calibration worth keeping: a ~1% yardstick gain
  is invisible in play; cf6m over l12wk_cos was ~18% on value error (0.127 → 0.1046)
  for +92. Not deployed.
- **Smart pruning** (Claude, Dec 16; Lc0's SmartPruning). `v2cpp_spr/` (= v2cpp_tm +
  UCI `SmartPrune`, default 0 = off; launcher `run_engine_bot_spr.sh`), run_lanes only:
  in a timed search, every 32 spins, remaining simulations ≈ nps so far × time left /
  SmartPrune; if the most-visited root move leads the second by more than that, the
  choice (most visits) cannot change and the search stops; `info string smartstop`.
  The time saved stays on the clock for later moves. Smoke (`spr_smoke.py`, 24 bench40
  positions, clock 20 s + 0.3, budget ~0.9 s): off 0.767 s a move, 36.2k nodes; 1.33
  0.485 s, stopped early 22/24, same move 23/24; 1.0 0.537 s, 24/24 same. Match 1.33
  vs 0, eval gate both, cpuct 2.0, `torch`, clock 30+0.3 (as the TM tests), 16 × 64,
  4 at a time, controller 6493, tag `spr133_vs_spr0`. At 252 games (Dec 16, 4:20
  am): +64 =103 −85, 45.8%, −29 (−62 to +4); no time forfeits. **Stopped at 280
  games: +67 =119 −94, 45.2%, −34 (−65 to −3).** Worse. Not tested why; a guess: a
  stopped search also stops growing the subtree the next move reuses (tree reuse
  carries ~half the tree), so the "saved" time is partly time taken from the next
  move.
- **Lane batch** (Claude, Dec 16). The bot's lanes run 48 positions a call, never
  tuned. `batch_sweep.sh` (job 6502): a copy of the gate's .ts per batch
  (`checkpoints/cf6m_gate_eval_bB_fused.ts`) with its own AOTI `.pt2` at batch B
  (`export_aoti.py --batch B`; its check loop now skips a short last slice, backup
  `.bak-2026-12-16`), then `v2cpp tree` on bench40, 20,000 sims, one lane:
  **batch 16 17,927 sims/s, 24 20,590, 32 22,633, 48 22,974, 64 23,669** (lane busy
  86-90%). So 32 costs 1.5% of the nodes for a third fewer leaves in flight under
  virtual loss. `v2cpp_lb/` (= v2cpp_spr + Backend `torch32`, `torch24`, `cuda2b32`,
  `cuda2b24`; launcher `run_engine_bot_lb.sh`). Match torch32 vs torch (48), eval
  gate both, cpuct 2.0, 0.5 s a move, 8 × 126, controller 6504, tag `lb32_vs_lb48`;
  and the bot's own setup, cuda2b32 vs cuda2 (2 GPUs a shard), controller 6509, tag
  `lb32x2_vs_cuda2`. At 5:30 am: torch32 +14 (−19 to +47) over 254 games; cuda2b32
  +6 (−41 to +53) over 122. Also torch24 vs torch (48), same setup, controller 6512,
  tag `lb24_vs_lb48`. **7:30 am: no effect.** torch32 vs 48 +201 =315 −192 over 708
  games, 50.6%, +4 (−15 to +24); cuda2b32 vs cuda2 +95 =159 −104 over 358, −9 (−36 to
  +18); torch24 vs 48 +60 =102 −60 over 222, 0 (−34 to +34). The last two stopped
  there; torch32 final (all 8 shards): +284 =460 −264 over 1,008 games, 51.0%, +7 (−9
  to +23). The bot stays at 48: virtual loss over
  48 leaves costs nothing measurable.
- **Pawn structure, two ways** (Jimmy's ideas, Dec 16).
  - **A pawn-only value net, gated with the two heads.** `pawn_head.py`: a 6 × 64
    residual CNN (512k parameters) that sees only the two pawn planes (canonical
    planes 0 = my pawns, 6 = theirs; no pieces, kings, castling or en passant),
    trained on cf6m's own value data and mix (evals_d22_third : evals_new = 0.69 :
    0.31, last 100k of each held out) to tanh(cp/400): it learns E[eval | pawns].
    60k steps × 1,024, lr 1e-3 warmup 1k cosine to 1e-5; job 6531, log
    `logs/pawnnet.out`, `checkpoints/pawnnet_{best,final}.pt`. Yardstick (all 200k)
    at 5-10k steps: MSE 0.275, against 0.313 for always answering 0 (cf6m_swa:
    0.0354), so pawns alone explain about an eighth of the eval's variance.
    Then `train_pawn_gate_cf.py` (job 6532, after 6531; log `logs/pawngate.out`),
    fitted exactly as the eval gate (4M SF19 positions, same seed and held-out
    180,813, target SF19 tanh(cp/400)), two designs: **soft3** (train_gate3_cf.Soft3
    over SF, BT4 and pawn values) and **ontop** (the live eval gate's value v plus
    w (v_pawn − v), w from train_gate_cf.Gate: the pawn net as a correction to what
    plays now). Reports every head alone, the live gate and both designs on SF19
    held-out and the yardstick. Smoke (20k positions, untrained gates): live gate
    SF19 0.03685 and SF head 0.03882, as recorded before. Prior: low (every gate
    has been level or worse, and the bucket heads showed the frozen trunk, not the
    head, is the limit); match only if the yardstick moves.
    **Result (Dec 16, ~11 am): nothing.** The pawn net plateaued at yardstick MSE
    0.2732 (always-0: 0.3135; held-out 0.2877, 54k positions/s, 60k steps). MSE / mean
    |error|, SF19 held-out | yardstick (all 200k): SF head 0.03882 / 0.1307 | 0.03544
    / 0.1044; BT4 head 0.04502 / 0.1470 | 0.04648 / 0.1260; pawn net 0.2347 / 0.3726 |
    0.2732 / 0.3898; live eval gate 0.03685 / 0.1274 | 0.03950 / 0.1104; **soft3
    0.03669 / 0.1273 | 0.04350 / 0.1195; ontop 0.03669 / 0.1273 | 0.04173 / 0.1162**.
    On SF19, where they were fitted, both gain 0.4% over the live gate; on the
    yardstick both are worse (+10% / +6% MSE). The gates give the pawn net almost no
    weight (SF19: 0.001 in endgames to 0.04 with 19-24 pieces). The trunk already
    knows what the pawn structure says. Not matched.
    `checkpoints/pawnnet_{best,final}.pt`, `cf6m_pgate_{soft3,ontop}.pt`.
  - **Pawn attention layers in the trunk.** `chessformer.PawnAttention`: every
    square attends only to squares with a pawn (either colour) or to a learned null
    slot; keys and values get a learned my-pawn / their-pawn embedding; a learned
    per-head bias by relative offset (15 × 15); 4 heads; used as x + PA(x) between
    encoder blocks, output projection initialised to exactly 0. `ChessFormerV2(...,
    pawn_attn=[...])`, saved as `pawn_attn` in the checkpoint; `train_v2.py`,
    `search_v2.load` and `chessformer_fast.FastChessFormer` (plain/fused exports)
    read it (cluster backups `*.bak-2026-12-16`; the Mac's copies patched the same
    way). `add_pawn_attn.py --ckpt checkpoints/cf6m_swa.pt --after 2,5 --out
    checkpoints/cf6m_pa_init.pt`: after blocks 3 and 6 of 8, 5.450M → 5.979M
    parameters, outputs identical to cf6m_swa (max diff 0); fused export within
    2.6e-4 / 4e-6, top move 100%. **Cost** (`pa_bench.py`, fused, float16, batch 48,
    torch.compile + CUDA graph, the engine's AOTI path): 2.582 → 2.907 ms a pass,
    **+12.6%** (ff1024 was +21% and lost −16 at equal time). Fine-tune by ff1024's
    recipe exactly (ddp_train.sh, 2 GPUs × 512, evals_d22_third + evals_new 0.31,
    300k steps, lr 2e-4 warmup 2k cosine to 1e-5, copies every 50k, bf16 gradients):
    job 6534, coral13, ~4.8 steps/s, ~17.5 h, ends ~5 am Dec 17; log
    `logs/cf6m_pa.out`, `checkpoints/cf6m_pa_*`. ff1024 serves as the control for
    "same recipe, more parameters" (it reached yardstick 0.1032 against swa's 0.1046
    and played level per node), so the pawn layers must beat that.
    **Crashed Dec 16, 7:55 pm, at step 170,000** (log validation then 54.2% / 0.0911, its
    best): an NCCL broadcast timed out after one rank stalled just after a save, as wdl12's
    did on Nov 3. Resumed from `cf6m_pa_latest.pt` (written a minute before) as job 6546,
    11:40 pm, coral09, log `logs/cf6m_pa_resume.out` (first part `logs/cf6m_pa_part1.out`);
    ends ~7:30 am Dec 17.
    **Result (finished Dec 17, ~7:30 am, all 300k steps; best = the last save, log 55.0% /
    0.0889 on its 10,240): nothing, slightly worse.** All 200k of the yardstick
    (`ts_yardstick2.py`, fused exports; export check policy 2.1e-4, value 5e-6, top move
    100%), top move / policy CE / value MSE / mean |err|: cf6m_swa 56.25% / 1.2413 /
    0.03544 / 0.1046; **cf6m_pa 56.14% / 1.2458 / 0.03583 / 0.1049**, behind in every
    piece-count bucket too; ff1024 (same recipe, the control) 56.39% / 1.2363 / 0.03483 /
    0.1032. So the same fine-tune with more FFN capacity gained a little and with pawn
    attention lost a little: with the pawn-only head (above), the trunk already has what
    the pawn structure says. Not matched (it is also 12.6% slower a pass).
    `checkpoints/cf6m_pa_{best,step*}.pt`, `cf6m_pa_best_fused.ts`.
- **Geometric Attention Bias in place of Shaw** (Dec 17; Jimmy: look for new research).
  Monroe et al. 2026, "Chessformer: A Unified Architecture for Chess Modeling" (arXiv
  2605.19091, Toronto; Leela-CF uses it, +100 Elo in Lc0), code CSSLab/maia3
  `models.py` (`MHA._sq_bias`). Per layer the tokens are compressed (d -> 16 a square,
  flattened, -> 128, GELU, LayerNorm, -> heads x 64, GELU, LayerNorm) into 64 mixing
  weights per head; one (4096 x 64) template matrix shared by all layers turns them into
  a (heads, 64, 64) bias added to the attention logits. Their ablation (Maia-3, ~4M
  params): GAB +83 Elo over absolute positions, a static relative bias +40. Content-
  dependent, unlike Shaw's static tables, and an additive bias means one fused
  `scaled_dot_product_attention` call instead of five einsums and their permutes.
  - `chessformer.GABAttention`, `ChessFormerV2(pos_enc="gab")`: as maia3's, plus a
    static 15 x 15 relative bias per head (`rel_bias`). `train_v2.py --pos-enc gab`
    (fresh cf6m nets), `pos_enc` saved and read back by `train_v2`/`search_v2.load`
    (cluster backups `*.bak-2026-12-17`; the cluster's `chessformer.py` differs from the
    Mac's in a few export-friendly lines, so patched, not copied). Not yet in
    `chessformer_fast` / `export_aoti` (the plain module may already be fast enough).
  - **Speed** (`gab_bench.py`, A4000, float16, batch 48, torch.compile + CUDA graph):
    bot's cf6m_swa fused 2.586 ms, random Shaw plain 2.648, **random GAB 1.407 ms
    (1.84x faster)**; eager + graph 3.60 / 4.86 / 1.88. Training: **17,000 positions/s on
    2 GPUs against ~5,900 for Shaw cf6m (2.9x)**.
  - **Transplant** (`gab_transplant.py --ckpt checkpoints/cf6m_swa.pt --out
    checkpoints/cf6m_gab_init.pt`): every matching weight copied (4.07M), Shaw tables
    dropped, their position-only product a^Q.a^K mapped exactly onto `rel_bias`, GAB
    generator fresh. Not function-preserving: same top move as cf6m_swa 4.5%, mean
    |value diff| 0.446 (2.9% without the rel_bias mapping). So the content-position
    Shaw terms carried most of it; the transplant is a new net with good features.
  - **Run `cf6m_gabT`** (job 6605, coral13, Dec 17 ~noon): `ddp_train.sh --init
    checkpoints/cf6m_gab_init.pt`, 2 GPUs x 1,024, evals_d22_third + evals_new 0.31, 400k
    steps, lr 4e-4 warmup 2k cosine to 1e-5, `--compile`, copies at 100k/200k/300k; log
    `logs/cf6m_gabT.out`. ~8.3 steps/s, ~13.5 h (820M positions; cf6m saw 2.8B). Step
    2,000: log validation 46.6% / 0.136 (recovering from the broken start). A
    from-scratch twin (`cf6m_gab`, `--pos-enc gab`, lr 6e-4) was started and cancelled
    at once: with another user active it would have left 1 GPU free. Run it when the
    cluster is quiet; cf6m's 2.8B positions would take ~46 h on 2 GPUs at this speed.
    Plan: yardstick (all 200k) against cf6m_swa; then match at equal time, where 1.84x
    nodes counts (cuda2's 1.58x was +60, AOTI's 1.2x +24).
    **9:25 pm, step 268,400 (lr 1.06e-4):** log validation (first 20,480) 53.4% / 0.1006,
    against cf6m_swa's 54.5% / 0.0943 on the same 20,480: behind, with a third of the cosine
    left (ff1024 was 0.0015 behind at 200k and finished ahead). The from-scratch twin was
    started once the cluster emptied: job 6624 (`cf6m_gab`, same 400k-step recipe, lr 6e-4
    warmup 3k), log `logs/cf6m_gab.out`.
    **Finished Dec 18, ~1:45 am** (400k steps; best = step ~390k, log 53.8% / 0.0978 on
    20,480, cf6m_swa 54.5% / 0.0943). **Yardstick, all 200k (`ts_yardstick2.py`): cf6m_swa
    56.25% / CE 1.2413 / MSE 0.03544 / |err| 0.1046; gabT 55.33% / 1.2768 / 0.03823 /
    0.1092**, worse in every piece-count bucket (+4.4% value error, −0.9 points top move):
    per node weaker than cf6m_swa, which had 3.4x the training positions. Export
    `export_gab.py --ckpt X.pt` (traces the plain module; exact) → `X_plain.ts`;
    `export_aoti.py --ckpt` now handles GAB nets (backup `.bak-2026-12-18`) →
    `cf6m_gabT_best_plain.pt2` (vs the .ts: value 5.8e-3, top move 99.88%). The cluster's
    `chessformer.py` had `torch.zeros(..., device=tokens.device)` for the policy's promotion
    pad, which a trace bakes to the CPU (the .ts then fails on CUDA); now `zeros_like`
    (backup `.bak-2026-12-18`; the Mac's copy already had it). **Match gabT vs cf6m_swa at
    equal time**, both `run_engine_bot_aoti.sh`, `torch`, cpuct 2.0, 0.5 s a move, 8 x 126,
    controller 6645, tag `gabT_vs_swa`: does 1.84x the speed outweigh the weaker net?
    **Result (Dec 18, 6:40 am, all 8 shards, no engine errors): +281 =430 −297 over 1,008
    games, 49.2%, −6 (−22 to +11): level.** So the speed bought back a 4.4% worse value
    error (for scale, ff1024's 1.3% better was worth 0 per node). A GAB net as well trained
    as cf6m should then come out ahead at equal time. The from-scratch twin is behind the
    transplant at the same step (275k: log 52.6% / 0.107 against 53.4% / 0.100), so the
    transplant start helped. **Continuation `cf6m_gabT2`** (job 6654, Dec 18 6:45 am):
    `--init checkpoints/cf6m_gabT_best.pt`, same mix, 2 GPUs x 1,024, 600k steps, lr 2e-4
    warmup 2k cosine to 1e-5, copies at 150k/300k/450k, ~20 h (another 1.23B positions,
    ~2.05B in all against cf6m's 2.8B); log `logs/cf6m_gabT2.out`.
    **From-scratch twin final** (job 6624, Dec 18 ~10:35 am, 400k steps; log 53.1% /
    0.1030): yardstick all 200k **54.55% / CE 1.3014 / MSE 0.04078 / |err| 0.1144**, behind
    gabT (55.33 / 0.1092) in every bucket. Not matched. `checkpoints/cf6m_gab_best{.pt,_plain.ts}`.
    **gabT2 final** (job 6654, Dec 19 2:37 am, 600k steps; log 53.6% / 0.0967 on 20,480):
    yardstick all 200k **55.51% / CE 1.2695 / MSE 0.03755 / |err| 0.1074** (gabT 0.1092,
    cf6m_swa 0.1046): the extra 1.2B positions closed ~40% of the value gap. Exports
    `cf6m_gabT2_best_plain.{ts,pt2}` (pt2 vs ts: value 7.3e-3, top move 99.83%). **Match vs
    cf6m_swa at equal time** (same setup as gabT's), controller 6687, tag `gabT2_vs_swa`.
    **Result (finished Dec 19, 3:09 pm, no engine errors): +311 =416 −283 over 1,010
    games, 51.4%, +10 (−7 to +26).** Ahead of gabT's −6, as its better yardstick
    predicted, but still not significant: level to slightly better than cf6m_swa.
- **Shaw attention from the 225-entry tables** (Dec 15, `attn_bench.py`): q·a_k,
  a_q·k and attn·a_v computed as matmuls against the (225, H, Dh) tables plus gathers
  and a collision-free scatter, instead of the 64×64-expanded tables. Exact (float32:
  policy 2e-4, value 2e-6) but **slower: 4.31 ms against 2.61 ms** a pass under
  torch.compile + CUDA graph (eager 6.01 vs 3.72), batch 48, eval gate: the 225-wide
  intermediates are 3.5× the 64-wide ones, the table is broadcast-copied per batch row,
  and the scatter costs as much as it saves. Compiled expanded form, per pass: GEMMs
  ~1.2 ms, fused softmax ~0.5, permute/clone copies ~0.6. Not pursued.
- **Subtree value bias correction, from KataGo** (Claude's pick, Dec 14, after
  Jimmy: "try whatever you want"). KataGoMethods.md: bucket nodes by a local
  pattern (Go: player, last two move locations, 5×5 stones around the last move);
  for every node with children, ObsError = NN value − visit-weighted mean of its
  children's MCTS values; each bucket keeps the mean error weighted by (visits −
  1)^α; a new node's value = NN value − λ × its bucket's mean. Reported +30-60 Elo
  in Go at λ 0.35, α 0.8 (current config defaults 0.45 / 0.85). Why here: the
  recorded conversion weakness is the value head misjudging a *kind* of position,
  and every offline fix (gates, bucket heads, routers) was flat; this learns the
  bias online, inside one search, from the search itself.
  - `v2cpp_sv/` (= v2cpp_pt + this; launcher `run_engine_bot_sv.sh`), `run_lanes`
    only. UCI `SvbcLambda` (0 = off), `SvbcAlpha` (0.8), `SvbcKey`: 0 = side to
    move, the last move's from/to, the piece now on `to`, the move before's `to`,
    and the 8 squares around `to` (the 3×3 pattern, Go's 5×5 analogue); 1 = side
    to move, pawn placement and piece counts. 2^20 buckets, cleared each search
    (carried-over nodes are left out). Per node: bucket, NN value, the value used,
    its current share of the bucket, and its virtual losses in flight, which are
    taken out before computing the subtree mean. Differences from KataGo: a node's
    correction is fixed when it is created (KataGo re-reads it on every visit, as it
    recomputes values from children; this engine keeps running totals); no carry-
    over of bucket weights between moves.
  - Smoke (`sv_smoke.py`, 8 positions × 8,000 nodes): λ 0 identical to the AOTI
    engine (moves, scores); λ 0.35 shifts scores by 1-19 cp, same moves 8/8; nodes
    in 2 s −0-4%.
  - Matches, each against λ 0 on the same binary, `torch`, cpuct 2.0, 0.5 s a move,
    8 × 126: `sv35k0_vs_sv0` (λ 0.35, key 0; controller 6166) and `sv35k1_vs_sv0`
    (λ 0.35, key 1; controller 6169). `ssh teach chessbot/match_status.sh
    sv35k0_vs_sv0`. Key 1 was cancelled before it played (weaker in the diagnostics
    below) for **λ 0.6, key 0** (`sv60k0_vs_sv0`, controller 6175).
- **Online value correction in the net's own feature space** (Claude's idea, Dec 14,
  "show me what you can do"). The bucket key above is hand-made; here the net decides
  which positions are alike. During a search a ridge regression maps a node's value
  features to its error (net value − subtree mean) and new leaves are corrected by
  its prediction: in effect the value head's last layer re-fitted online, by the
  search, per move. No engine I know does this (KataGo: hashed patterns; test-time
  training: changes weights).
  - `feat_export.py --gate checkpoints/cf6m_gate_eval.pt --dims 32` →
    `checkpoints/cf6m_gate_eval_feat32_fused.ts` + `.pt2`: the eval gate net with a
    third output, the SF head's 256 hidden units (what its last linear layer reads;
    249 ever active) reduced by PCA on 50k yardstick positions to 32 unit-variance
    components (92.6% of the variance). Policy and value identical to the plain
    export. **One global linear map of the features explains only 4.5% of the gated
    value's error against SF d22** (MSE 0.03921 → 0.03736, held out): no fixed
    miscalibration to remove, so any gain must come from errors being local to a game.
  - `v2cpp_ovc/` (launcher `run_engine_bot_ovc.sh`), replacing v2cpp_sv's per-node
    arrays (38 bytes × ~36 nodes a simulation: GBs at the bot's 3M cap) with records
    for evaluated nodes only (hash map node → record); the cache also keeps each
    position's features, else half the leaves (cache hits) would have none. Net: the
    third output read through plain, graph and AOTI paths (`EvalJob::feats`). Feature
    fit: 33 × 33 normal equations updated incrementally (a node's share refreshed
    when its child visits grow 25%, so log-many updates), Cholesky refit every 256
    leaves. UCI `FeatLambda` (0), `FeatRidge` (20), `FeatAlpha`, `FeatCap`, `FeatMin`,
    and **`OvcDiag`**: learn and measure without changing play. Each node keeps the
    corrections it *would* have had at creation (bucket and feature); when it reaches
    16 child visits they are scored against its actual error then (`ovc:` and
    `ovcsums:` lines on stderr; `ovc_diag.py NODES [OPT=V ...]` on bench40,
    `ovc_sums.py LOG` pools and gives each predictor's R² as used and at its best
    shrink, which is the λ the data would pick).
  - **Diagnostics, 40 positions × 20,000 nodes, 37,521 matured nodes, rms error
    0.118:** KataGo buckets (key 0) R² +0.085 as used at shrink 1, **best shrink 0.61
    → R² +0.146**; pawn-structure buckets (key 1) best 0.43 → +0.081; feature ridge
    ρ 20: −0.199 at 1, best 0.37 → +0.098; ρ 200: +0.017, best 0.52 → +0.124. So the
    search's own results predict ~15% of the net's error variance in nodes it has not
    yet seen; the local move pattern beats the learned features so far, and the
    feature fit wants more regularisation.
  - **Feature-fit sweep** (`ovc_sweep.sh`; the bucket numbers are the same run's;
    "blend" = the best a·bucket + b·feature, from the cross term): ρ 2,000: feature
    best 0.58 → +0.105, **blend 0.51 × bucket + 0.43 × feature → R² +0.201**; ρ
    10,000: +0.072, blend +0.180; ρ 2,000 with flat weights (FeatAlpha 0): +0.063,
    blend +0.172; FeatAlpha 0.5 capped at 64: +0.092, blend +0.189; FeatMin 16:
    +0.089, blend +0.193. The two predictors are complementary: together a fifth of
    the error variance.
  - **Match: the blend vs the bot's exact setup**, A = `run_engine_bot_ovc.sh` +
    `cf6m_gate_eval_feat32_fused.ts` with `SvbcLambda=0.5,SvbcKey=0,FeatLambda=0.43,
    FeatRidge=2000`, B = `run_engine_bot_aoti.sh` + `cf6m_gate_eval_fused.ts`; torch,
    cpuct 2.0, 0.5 s, 8 × 126; controller 6177, tag `ovcblend_vs_aoti`. The λ 0.35
    bucket match was stopped at 38 games (+12 =15 −11, +9, ±88) to make room. **λ 0.6
    (key 0) vs off, final (stopped Dec 15, 10 am): +196 =377 −193 over 766 games, 50.2%,
    +1 (−16 to +19): neutral.** KataGo's correction does nothing measurable here. λ 0.6
    ran one shard at a time (`match_ctl.py --max-running 1`, new; controller
    6180, seeds from 3).
  - **What in the key carries the signal** (`SvbcKey` 2 = landing square, the piece
    on it and its 3×3, no from-square or previous move; 3 = from, to and the previous
    move's to only): best-shrink R² key 0 +0.146, **key 3 +0.136, key 2 +0.125**
    (blends with features +0.201 / +0.191 / +0.173). Both halves carry most of it, so
    this is weak evidence for history planes, not strong. Key 3 ("this move, played
    elsewhere in the tree, came out better or worse than the net thought") is close
    to RAVE / all-moves-as-first (Gelly & Silver 2007) used as a value-bias correction:
    KataGo's method in chess is partly RAVE rediscovered.
  - **OvcCarry** (`v2cpp_ovc2/`, `run_engine_bot_ovc2.sh`): keep the bucket sums and
    the feature fit's normal equations between the searches of a game, scaled by
    the factor at each new search (0 = afresh, as before); in `ovc_memory()`,
    cleared by ucinewgame / setoption. `ovc_game_diag.py GAMES NODES` runs OvcDiag
    move by move through games of `data/g2_vs_g1_s1.pgn` (plies 8-89);
    `ovc_carry.sh` compares carry 0 / 0.5 / 0.8 over 4 games at 20,000 nodes.
    (First run identical for all three: every search calls `forget_tree()`, which I
    had made clear the memory; now only ucinewgame / setoption clear it.)
    **In games, 14,133 matured nodes, rms error 0.134, best-shrink R² feature /
    bucket / blend: carry 0 +0.026 / +0.052 / +0.069; carry 0.5 +0.066 / +0.088 /
    +0.134; carry 0.8 +0.078 / +0.089 / +0.144 (blend 0.44 × bucket + 0.77 ×
    feature).** In games the reused tree means most new nodes are deep, and without
    carry each search relearns from nothing: a third of the bench40 figure. Carry
    doubles it; the feature fit gains most (best shrink → 0.9).
  - The bench40-tuned, no-carry blend match was stopped at 16 games (+4 =9 −3) for
    **`ovccarry_vs_aoti`**: `run_engine_bot_ovc2.sh`, `SvbcLambda=0.44, SvbcKey=0,
    FeatLambda=0.77, FeatRidge=2000, OvcCarry=0.8` vs the bot's AOTI setup, 8 × 126,
    controller 6200.
  - **Cost** (`ovc_speed.py`, 16 bench positions, 2 s, median nodes/s): AOTI 27,200;
    ovc2 with corrections off 26,700, on 22,600 (−17%: a hash lookup per path node
    per simulation). **`v2cpp_ovc3/`** (`run_engine_bot_ovc3.sh`): vector index
    instead of the hash map, bucket shares refreshed only when a node's child visits
    grow 10%: on 24,300 (−11%), diagnostic unchanged (blend +0.144). The carry match
    was moved to it after 10 games (+3 =3 −4): **`ovc3_vs_aoti`**, same options,
    controller 6204.
  - **Result: stopped at 86 games, +19 =31 −36, 40.1%, −70 (−132 to −12).** The
    diagnostics did not carry over to play. Likely reasons, none tested: R² was
    scored on nodes that reached 16 child visits (the lines the search cares about),
    but the correction hits every new leaf, most of which never get there; the
    shrinks were fitted in-sample; a correction that differs between sibling moves
    adds noise to exactly the comparisons the search makes (as with the routed value
    heads, Dec 9); and 11% fewer nodes. The bucket-only match at λ 0.6 continues.
- **Why White scores ~65% in every match** (Dec 15). Citrus self-play (att3, att5,
  bgate, aoti1 PGNs, 3,620 games) 65.5% for White; Citrus vs Lc0 64.4%; the CCRL
  gauntlet 66.9%. **Stockfish 8 against itself from the same openings** (`uci_match.py`,
  0.1 s, 1 thread, seeds 1-4 × 126, `data/sf8self_s*.pgn`): **67.1%** (+258 =160
  −86). So it is the 8 random opening plies (White moves first in the resulting
  mess), not a colour weakness in Citrus. Colour-swapped pairs cancel it.
- **Audit of the live bot's games** (Dec 15, `lichess_audit.py`). Lichess's bulk
  export (`/api/games/user/…`) answers 404 for the bot, so the 682 game ids in the bot
  logs since Dec 3 were fetched one by one from `/game/export/ID` (1.5 s apart, on wolf;
  `data/lichess_audit/games.pgn`, 669 games). **Summary: rapid only, all against bots,
  +478 =149 −33 (83.7%)**; White 89.0%, Black 78.0%. 100% against everything below
  2200; 2500s 86%, 2600s 80%, 2700s 63%, 2800s 55%, **2900s 37% (+3 =63 −27 of 93)**.
  **3 losses on time, caused by my Dec 4 reconnect back-off:** in those games Lichess
  ended the game stream after every move; any stream shorter than 30 s counted as a
  "quick repeat", so the bot waited 10 s before reopening it, on its own clock, after
  each reply (`D0R6jAWj`, 4 pawns up against a 1587 bot, clock 720 → 9 s in 41 moves;
  also `D25RPJUi`, `UEe10NkR`). 91 bot moves in these games took 8+ s more than the
  budget. **Fixed Dec 15, 12:30 am** in `~/lichess-bot/lib/lichess_bot.py` (backup
  `.bak-2026-12-15`): a stream that brought a new move counts as working (reconnect at
  once); the wait is at most 4 s. lichess-bot starts each game with `spawn`, so every
  new game imports the fixed file without a restart. **Wrong:** games run in a
  `multiprocessing.pool.Pool` whose workers start with the bot, so they kept the old code.
  Found from the log at 3 am: 10-s waits again (230 in game DruG8PyE, which was lost on
  time, the 4th such loss; WCP00kNL bleeding ~8 s a move). An immediate restart
  mid-game was refused by the permission check, so the bot is handed over between games:
  new job 6281 (`--config config_aoti.yml`, log `bot_gate_eval_aoti_2.out`) queued
  `afterany:6160`, `bot_stop.sh 6160 23:59` (job 6282). Lesson: a lichess-bot change
  needs a restart. WCP00kNL was won anyway (mate). Handed over at 3:15 am between games;
  job 6281 (coral10) runs the fixed code (log line numbers moved: `lichess_bot.py:890`)
  and its first game started normally. By ~5 pm: 54 games, no time losses; two games had reconnect
  storms (337 and 320 reconnects, all waits ≤ 4 s) and both were won (uyAGdWyc, j8EkU8Lw).
  Rapid 2879. **Moved off coral10 Dec 16, 3:31 pm** (Jimmy: yes): root set coral10
  `draining` ("need reboot"), which would have waited for the job's limit (Dec 22). New
  job 6544 (same config `config_aoti.yml`, `--exclude=coral10`, 7 days, coral08, log
  `~/lichess-bot/logs/bot_gate_eval_aoti_3.out`) queued `afterany:6281`; `bot_stop.sh
  6281 23:59` (job 6545) cancelled 6281 between games. Loaded the gate on lanes
  torch@0:48, torch@1:48; first game sMyA1GAK normal at ~48k nodes/s. coral08 was set
  draining the same evening (root rebooting node by node), so moved again (Jimmy: sure):
  job 6547 pinned to the rebooted coral10 (`-w coral10`, log `bot_gate_eval_aoti_4.out`),
  `bot_stop.sh 6544` (job 6548) cancelled 6544 between games at 11:46 pm. Note
  `bot_stop.sh`'s deadline is an HH:MM string compare, so it cannot run past midnight. Also seen: the time management
  (clock / 30 + 0.8 × increment) settles at ~6 × the increment in long games (24 s at
  +4), so 48 of 669 games went under 60 s. Stockfish 19 scoring of the 182 non-wins
  (400k nodes a position): job 6246, `data/lichess_audit/report.txt` (per game),
  `nonwins.jsonl` (every position).
  **Result: the Lichess non-wins are not conversion failures and not blunders.**
  Draws: in only **2 of 149** had the bot ever reached ≥ 0.85 expected score (SF19, Lichess's
  win-probability curve); most were level throughout. Losses (30 not on time; 27 against
  2900+ bots, **25 of 30 as Black**): the bot was never better (best ever ~0.50), the
  largest single drop is small (median 0.09 expected score, > 0.2 in only 3 games), and
  the drops add up to ~0.56 over the game. The game first falls below 0.25 at a median of
  ~ply 110 with ~18 pieces: a slow middlegame squeeze. So the old conversion weakness
  no longer shows on Lichess, and what is left needs general strength, not a fix for one
  kind of position.
- **Clock-based matches, for testing time management** (Dec 15). `uci_match.py --tc
  B+I` plays with a real clock: wall time is measured around each engine call, a flag
  loses (a draw if the other side cannot mate); backup `uci_match.py.bak-2026-12-15`.
  `cf_pair_match.sh` takes `TC=B+I`, `match_ctl.py --tc` (backups `.bak-2026-12-15`).
  Smoke (SF8 vs SF8, 3+0.03): clean. `v2cpp_tm/` (= v2cpp_aoti, `run_engine_bot_tm.sh`)
  has the budget formula as options: clock / `TmMovesToGo` (30) + `TmInc` (0.8) ×
  increment, at most `TmMax` (0.3) × clock; defaults = the bot. The equilibrium clock in
  a long game is TmMovesToGo × (1 − TmInc) × increment (6 × at the defaults).
  **First test: TmInc 0.5 vs 0.8** (equilibrium 15 × vs 6 × the increment: a reserve for
  long endgames), 30+0.3 (1/20 of a 10+6 game), cpuct 2.0, eval gate both, 8 × 64,
  one shard at a time, controller 6248, tag `tminc05_vs_tm`. First 21 games: no time
  forfeits.
  At 3 am: TmInc 0.5 −5 (−81 to +70) over 64 games; no time forfeits in either test.
  ~5 pm (the cluster emptied in the afternoon): TmInc 0.5 −6 (−28 to +17) over 536 games;
  TmMovesToGo 20 +13 (−10 to +37) over 476.
  **Final (controllers done Dec 16, 12:31 / 3:41 am; no time forfeits): TmInc 0.5
  +174 =264 −184 over 622 games, 49.2%, −6 (−26 to +15); TmMovesToGo 20 +187 =302
  −169 over 658, 51.4%, +10 (−10 to +29).** Neither significant; the bot keeps 30 /
  0.8. TmMovesToGo 20 leans better (both runs +9 to +13). **More games** (Dec 16, 7:30
  am): same setup, new openings (seeds 101-116 × 64), controller 6521, tag
  `tmmtg20b_vs_tm`; pool with the first 658. 9:30 am: +6 (−21 to +32) over 312; pooled
  +263 =467 −240 over 970, 51.2%, about +8 (roughly −9 to +25).
  ~11 am: second run +3 (−21 to +26) over 414; pooled +291 =511 −270 over 1,072,
  51.0%, about +7.
  **Second run final (all 16 shards, Dec 16 afternoon; no tracebacks): +271 =504 −249
  over 1,024 games, 51.1%, +7 (−8 to +23). Pooled with the first: +458 =806 −418 over
  1,682 games, 51.2%, +8 (about −4 to +20).** Consistently a few Elo ahead, still not
  significant; the bot keeps TmMovesToGo 30 (a change worth at most ~+8 is Jimmy's call).
  At 10 am: TmInc 0.5 −4 (−42 to +34) over 192 games; TmMovesToGo 20 +9 (−34 to +52)
  over 154; still no time forfeits. Both shards idle since ~8 am: another user's 13
  jobs filled the cluster and the controllers yield.
  **Second: TmMovesToGo 20 vs 30** (a third more time a move early, a lower clock
  later), same setup, controller 6268, tag `tmmtg20_vs_tm`.
- **cpuct 2.0 vs 2.5 again, bigger** (Jimmy, Dec 1): `cpuct_ctl.py C TAG SEED0 SHARDS`
  (job 5239), a 1-core controller that fills free GPUs with `cf_cpuct.sh` shards
  (cf6m_swa_fused, now on `LAUNCHER=./run_engine_bot_graph2.sh`, 126 games at 0.5 s
  each), keeps 2 GPUs free while others are active, cancels its newest shard while
  anyone waits, stops at `~/chessbot/cpuct_STOP`. Run: `cpuct_ctl.py 2.0 cpuct2 101 20`
  = 20 shards, seeds 101-120 (new openings), ~2,500 games, ~3 h. Status
  `ssh teach chessbot/cpuct_status.sh cpuct2 2.0`. Earlier (Nov 24, old engine):
  2.0 vs 2.5 +9 (−17 to +35) over 378 games.
  **Result (all 20 shards done Dec 1, 1:55 pm): 2.0 vs 2.5 +711 =1159 −650 over
  2,520 games, 51.2%, +8 (−2 to +18).** Same lean as Nov 24's +9, still not
  significant on its own; the bot's setting is unchanged (2.5).
  To make room (Jimmy): **cluster `data/evals_d22.bin` deleted Nov 30** after its
  md5 matched the Mac's `data/archive/evals_d22.bin` (b116cd5c…, re-checked both
  sides); quota 47.0 → 33.3 GB. `evals_new.bin` stays; `--pool lichess` and any
  rehearsal on the old evals need it copied back.
  **Lichess bot offline since Nov 30, 9:37 am**: job 4158 was cancelled mid-game
  (Slurm: "CANCELLED … SIGNAL Terminated", plus an oom_kill event); nothing queued.
  Smoke-tested on the Mac with a fake
  stream first: heads equal at step 0, original weights unchanged, only the
  new head's 6 tensors move. **Context:** the CNN version (Nov 18), which
  *replaced* l12wk_cos's head, played −6 to −40 against the original at 1 s a
  move (cp_l12bt4v_* logs): it learned BT4 (0.087) but lost the Lichess
  yardstick (0.128 → 0.143).

- `data/evals_d22.bin` — 200M Stockfish evals at depth 22, 14.4GB, 72 bytes
  a record. Took 8.3 hours to extract; do not delete casually
  **Moved to the Mac (`data/archive/evals_d22.bin`) on Oct 24** to make room
  for fishtest; the cluster keeps `data/evals_d22_valtail.bin` (200k, the
  yardstick) and `data/evals_d22.hash.npy` (sorted 64-bit fingerprints of
  all 200M positions, `extract_evals.py --hash`). The Sep extraction
  stopped at its 200M cap after 293.5M of the database's lines; the
  database had 416.4M on Oct 27 (updated Oct 5), and its order is kept
  (99.97% of the first 42k deep positions are already ours)
- `data/evals_new.bin` — the positions past that point, streamed by
  `fetch_evals.sh` (job 1231, Oct 27, ~15 h at ~7,900 lines/s; resumable,
  de-duplicated against the fingerprints)
- **Nov 2: both Lichess eval files are off the cluster** to make room for
  fishtest again. `evals_d22.bin` (it had been copied back) and
  `evals_new.bin` + `evals_new.hash.npy` now live only in the Mac's
  `data/archive/`, md5-checked against the cluster copies before deletion
  (`md5_evals.txt`, `md5_evals_new.txt`). The cluster keeps the valtail,
  `evals_d22.hash.npy` and `evals_new.bin.progress`. Fine-tunes that
  rehearse on them (`wk12_ft.sh`) need them copied back first (~15 min
  per 6 GB). The same day every `*_latest.pt` was replaced by a
  weights-only `NAME_final.pt` (checked identical), so those runs can no
  longer resume with their optimizer state.
- `data/fishtest/` — the 12 converted fishtest files (21GB) were deleted
  after ft24 finished (job 1232, Oct 27); `lists/`, `*.done` and the
  conversion logs remain, so `convert_fishtest.py --list` rebuilds them.
  **Rebuilt Nov 2** (jobs 1468–1479, all 12 lists at once, ~1–1.5 h):
  292M records, 21.0 GB, each file's position count identical to Oct's.
  The October `.done` markers are in `data/fishtest/done_oct27/`
- `data/lc0/*.bin` — 57.8M Leela positions, 10.3GB, 192 bytes a record.
  **Deleted Oct 1** to free quota, since fine-tuning on it made the net
  weaker. `fetch_lc0.py` can download and convert it again
- `data/scores/` — `mine_hard.py` results for `mix_best`, ~1GB
- `policy_index.py` — Leela's 1,858 move names, fetched from their repo

---

## Training

**On Stockfish evals** (what produced `v2_best.pt`):

```bash
./.venv/bin/python -u train_v2.py --data data/evals_d22.bin \
    --blocks 12 --channels 256 --steps 0 --lr 5e-4
```

Policy loss is ordinary cross-entropy against one move; it bottoms out near
zero. Roughly 11 steps/s on an A4000, ~9.7 hours an epoch over 200M records.

**On Leela distributions** (what produced `lc0_best.pt`):

```bash
./.venv/bin/python -u train_lc0.py --data 'data/lc0/*.bin' \
    --init checkpoints/v2_best.pt --steps 0
```

Quote the glob or the shell eats it. `--init` starts from an existing v2
checkpoint instead of random weights.

**The loss here does not bottom out at zero.** It is cross-entropy against
a soft target, so its floor is the target distribution's own entropy —
measured at **1.555 nats** for this data. Validation policy loss minus
1.555 is the KL divergence, and that gap is the real progress measure:

- started around 0.31
- under 0.20 is a solid improvement
- under 0.15 is probably near what this data supports

Stop when that gap stops shrinking, not at a fixed epoch count.

```bash
grep validation ~/chessbot/logs/lc0train.out | tail -20
```

---

## Testing

```bash
# the comparable measurement — same settings as the +17 Elo baseline
python match_v2.py --games 100 --nodes 325 --sims 400 --quiet \
    --ckpt checkpoints/lc0_best.pt --pgn games.pgn

# play it yourself
python search_v2.py --ckpt checkpoints/lc0_best.pt --sims 2000

# speed check
python search_v2.py --bench --sims 2000

# realistic speed: replays games, searching every second move, and compares
# two versions of the code (each variant runs in its own process)
python bench_search.py --old ~/chessbot --new ~/chessbot_next
```

`--opening N` sets random opening plies, default 6. **`--opening 0` makes
every game identical**, because both engines are deterministic — useful for
one reproducible study game, useless for measurement.

Converting the value head's output to centipawns: `cp = 400 * atanh(v)`.

---

## Lichess

The bot lives at `~/Desktop/lichess-bot`, own venv, `config.yml` points
`name:` at a launcher script in the chessbot folder. **It runs v2**
(`name: "run_engine_v2.sh"`), and `uci_options` sets
a `Checkpoint`, so it plays the chosen net rather than `uci_v2.py`'s own
default (`v2_best.pt`). On the cluster copy (`~/lichess-bot/config.yml`,
the one in use since Sep 15) that is `checkpoints/mix_best.pt`; the
engine logs `info string loaded checkpoint …` at the start of each game.
Since Oct 4 the defaults are the shipped values — `search_v2.DEFAULT_CKPT`
is `mix_best.pt`, `C_PUCT` 2.5, castling fix on, FPU off, draws only once
they happen — so the bot needs no `uci_options` beyond the checkpoint, and
`setoption Checkpoint` no longer reloads a net that is already loaded
(before, every game loaded `v2_best` at the handshake, then `mix_best`
again on the first move's clock). `search_v2.load`
rejects v1 checkpoints outright, which is better than silently misplaying.

```bash
cd ~/Desktop/lichess-bot && source .venv/bin/activate && python lichess-bot.py
```

**Pondering** (Oct 4): `uci_v2.py` runs searches in a background thread,
so it handles `go ponder` (search the position after the expected reply,
silently, no deadline), `ponderhit` (the normal budget starts now; the
search keeps everything done on the opponent's clock) and `stop`, and its
`bestmove` names the expected reply. Enable with `ponder: true` under
`engine:` in lichess-bot's `config.yml`. A ponder search caps at 150k
simulations (`PONDER_SIMS`) and then waits.

Time management searches against a **deadline**, not a fixed simulation
count, so the full clock allocation gets used. `info` lines report measured
`nodes`, `nps` and `time`. A 15% safety margin is deliberately left unspent
to cover network latency. `MOVES_TO_GO = 30` in `uci_v2.py` is a flat
assumption and is the crudest part of the time management.

**Rating history.** A snapshot of `lichess.org/@/Jimmy_inc3710` before each
change of net, so each net's games can be told apart afterwards. `?` means
Lichess still treats the rating as provisional. Rapid is the pool that
matters: matchmaking offers 3–15 minutes plus 1–30 seconds, which Lichess
mostly classes as rapid.

| recorded | net that had been playing | rapid | blitz | classical | bullet | games |
|---|---|---|---|---|---|---|
| 2026-09-29 | `v2_best.pt` (cluster copy, step 2,744,000) | 2282 (237) | 2163 (96) | 2418? (12) | 2138? (10) | 365 |
| 2026-10-02 | `mix_best.pt` (step 12,000), search changing underneath — see below | **2437** (360) | 2262 (115) | 2419? (24) | 2138? (10) | 523 |
| 2026-10-06 | **v2 final**: `mix_best.pt`, cpuct 2.5, castling fix, pondering | **2514** (438) | 2281 (126) | 2463 (30) | 2138? (10) | 604 in these pools |
| 2026-10-07 | v2 final, unchanged (bot stopped Oct 7) | **2568** (496), peak 2571 | 2284 (136) | 2472 (33) | 2138? (10) | 675 in these pools |
| 2026-10-15 | v2 final (one rapid game since, from the Mac, humans only) | 2558 (497) | 2284 (136) | 2472 (33) | 2138? (10) | 676 in these pools |
| 2026-10-16 | `v3B_ep3.pt` (Python, job 966; incl. the game abandoned by the stop) | 2527 (524) | 2294 (137) | 2481 (35) | 2138? (10) | 706 in these pools |
| 2026-11-01 | `mix_best.pt` on the C++ engine (from Oct 16) | 2516 (554) | 2312 (145) | 2436 (36) | 2138? (10) | 745 in these pools |
| 2026-11-06 | `l12wk_cos_final.pt`, C++ engine (Nov 1 – Nov 5) | **2737** (732) | 2400 (170) | 2545 (52) | 2138? (10) | 964 in these pools |
| 2026-11-10 | `l12wk_cos_final.pt`, C++ engine + mate solver from Nov 7 (Nov 6 – Nov 10, 12:39 pm); peak rapid 2779 (Nov 9) | 2726 (926) | 2476 (202) | 2523 (67) | 2138? (10) | 1,205 in these pools |
| 2026-11-11 | `l10wk_cos_final.pt`, Nov 9 engine code, `torch` backend, caps 3M / 2.4M (Nov 10, 12:39 pm – Nov 11, 11:20 am) | 2722 (975) | 2504 (215) | 2556 (70) | 2138? (10) | 1,270 in these pools |
| 2026-11-14 | `gwA_final.pt`, same engine code (Nov 13, 11:29 pm – Nov 14, 1:30 pm) | 2732 (998) | 2517 (220) | 2568 (76) | 2138? (10) | 1,304 in these pools |
| 2026-11-23 | `l12wk_cos_final.pt`, same engine code (Nov 14, 1:30 pm – Nov 20; incl. the 52 time forfeits of Nov 14-19, then the stream patch) | 2637 (1288) | 2510 (262) | 2564 (103) | 2138? (10) | 1,663 in these pools |
| 2026-11-24 | `cf6m_swa.pt`, plain export, patched engine (Nov 23, 10:03 pm – Nov 24, 10:10 am) | 2647 (1310) | 2509 (265) | 2591 (108) | 2138? (10) | 1,693 in these pools |
| 2026-12-03 | `cf6m_swa_fused.ts`, CUDA graphs (Nov 24, 3:29 pm – Nov 30, 9:37 am; rapid only, 2500+ from Nov 24 evening) | **2788** (1595) | 2510 (266) | 2591 (108) | 2138? (10) | 1,979 in these pools |
| 2026-12-22 | eval gate `cf6m_gate_eval_fused.ts`, cpuct 2.0 (Dec 3, 9:18 am – Dec 21, 5:31 pm; two GPUs from Dec 10, AOTInductor engine from Dec 14) | **2879** (2547) | 2510 (266) | 2591 (108) | 2138? (10) | 2,931 in these pools |

**Bot offline since Dec 21, 5:31 pm**: job 6547 was cancelled mid-game (Slurm:
"CANCELLED … SIGNAL Terminated"; game VAWK8CVg, +0.73 at move 26, then lost on
time, −7). Nothing queued behind it.

**From Dec 14, 9:26 pm the bot runs the AOTInductor engine** (`v2cpp_aoti/`,
`run_engine_bot_aoti.sh`, `config_aoti.yml`; same eval-gate net, cuda2, cpuct 2.0,
~1.2x the nodes; +24 (+3 to +45) against the previous engine over 594 games), job
6160, coral10, 7 days, log `~/lichess-bot/logs/bot_gate_eval_aoti.out`. From Dec 10
to Dec 14 it was the same on `run_engine_bot_2gpu.sh` (job 5680).

**From Dec 3, 9:18 am the bot plays the SF + BT4 eval gate at cpuct 2.0**
(Jimmy's call): job 5325, coral08, `-c 4 --mem=32G` (job 4158 had been killed
with an oom_kill event at 16 GB), 7 days, log
`~/lichess-bot/logs/bot_gate_eval_c20.out`; config backup
`config.yml.bak-2026-12-03`. Three changes in `config.yml`: `name:
"run_engine_bot_graph2.sh"` (v2cpp_graph2, the Nov 27 `wait_ready` fix for the
0-node first search that gates hit; same 3M / 2.4M caps), `Checkpoint:
"checkpoints/cf6m_gate_eval_fused.ts"`, and `CPuct: "2.0"`. Basis: the gate +9
(−11 to +28) against cf6m_swa over 714 games, and 2.0 vs 2.5 +10 (0 to +21) over
2,520 games of the gate against itself. The engine logged `loaded checkpoint
checkpoints/cf6m_gate_eval_fused.ts`; first game (rOWKsMxx, 15+6 against
RookChessBot 2661) normal from move 1.
**First 23 hours (to Dec 4, 8:30 am): 49 rapid games, +35 =14 −0** (30 mates, 1
resignation, 4 opponents out of time), rapid 2788 → **2840**. But the Nov 19 stream
patch misbehaves: in 4 games (3VVn35IH, uikuJ1pi, YX8wsOEg, dpZYbzrU) the game stream
kept ending at once (`StopIteration`) and the patch reconnected in a tight loop, several
times a second, ~7,000 times in all, until lichess-bot's own limiter and Lichess (61 HTTP
429s) throttled it to one try a minute. The bot still won or drew all four, but the
reconnect needs a backoff.
**Fixed Dec 4** (Jimmy: go ahead) in `~/lichess-bot/lib/lichess_bot.py` (backup
`lichess_bot.py.bak-2026-12-04`; the Nov 19 original stays as `.bak-2026-11-19`): the first
reconnect after a stream that lasted 30 s is still immediate (what rescued games after Nov
19); each quick repeat waits 1, 2, 4, 8, then 10 s; a failed reconnect logs one warning line
instead of a traceback (`get_ongoing_games` already swallows errors, so the active-game
check cannot end the thread). Restart between games: new **job 5385** (coral08, `-c 4
--mem=32G`, 7 days, same config) queued `afterany:5325`, `bot_stop.sh 5325 23:59` (job
5386) cancelled 5325 at 8:43 am after a won game (f1NpMvCK, mate); new log
`~/lichess-bot/logs/bot_gate_eval_c20_2.out`. Loaded `cf6m_gate_eval_fused.ts`, first game
gfeoGRZg normal (~20k nodes/s). The "100 games a day against bots" and "Unexpected engine
output: info string loaded checkpoint" warnings at start are old and harmless.

**From Nov 24, 3:29 pm the bot plays `cf6m_swa_fused.ts` with CUDA graphs**
(Jimmy's call; job 4082, coral08, `-c 4 --mem=16G`, 7 days, log
`~/lichess-bot/logs/bot_cf6m_swa_graph.out`; config backed up as
`config.yml.bak-2026-11-24`). Config: `name: "run_engine_bot_graph.sh"`
(exports `V2CPP_CUDA_GRAPH=1`, runs `v2cpp_graph/v2cpp`), `Checkpoint:
"checkpoints/cf6m_swa_fused.ts"`, `Backend: "torch"` (one lane; two lanes
not strength-tested). Same net as cf6m_swa within float16 rounding (see the
ChessFormer section). Checked first on coral12 (`bot_graph_check.sh`): three
`go ponder` → `ponderhit` cycles with a clock (41,554 and 71,884 simulations
carried over, 17,000-22,600 nodes/s) and 4 games at 0.5 s against l12wk_cos,
clean. First Lichess moves 22-38k nodes/s.
Same day: a graph-vs-plain match of cf6m_swa (`cf_speed_match.sh`, jobs
4083-4086) was cancelled by Jimmy after 14 games (graph engine +9 =3 −2, too
few to mean much) in favour of **cf6m_swa (bot setup, graphs) vs l12wk_cos
(bot setup until Nov 20), 0.5 s a move**: `cf_vs_l12wk_match.sh SEED 126`,
jobs 4087-4090 (seeds 1-4, coral09/10, not coral08 beside the bot), logs
`logs/cf_vs_l12wk_05s_sS.out`, PGNs `data/cf_vs_l12wk_05s_sS.pgn`.

**From Nov 23, 10:03 pm the bot plays `cf6m_swa.pt`, the transformer**
(Jimmy's call; job 3978, coral11, `-c 4 --mem=16G`, 7 days, log
`~/lichess-bot/logs/bot_cf6m_swa.out`; only `Checkpoint` changed, l12wk_cos
config backed up as `config.yml.bak-2026-11-23`). The bot's engine could not
run it at first: on CUDA `v2cpp` runs the net in float16, and C++
`Module::to(kHalf)` converts *every* tensor, so cf6m's 12 int64 buffers
(policy move indices, Shaw relative-position indices) became float16 and
failed as indices ("the network failed on lane torch", then `bestmove` from an
empty search: Nh3 from the start). Python's `.half()` converts only floats, so
the Python checks passed. Fixed in `net.h` (only floating-point parameters and
buffers go to half; the CNNs have no other kind, so unchanged for them) on the
Mac and in `v2cpp_bot/` (old binary and `net.h` kept as `*.bak-2026-11-23`;
built and tested first in `v2cpp_cf/`, `run_engine_v2cpp_cf.sh`,
`cf_engine_check2.sh`). Checks on coral11: TorchScript = Python exactly in
float32 (4,096/4,096 top moves); engine float16 evals within 1 cp of float32;
l12wk_cos on the patched build same evals and speed as before. **Speed: cf6m
~6,700-8,600 nodes/s after warm-up against l12wk_cos's ~16,000-20,700 (2.4x
fewer)**; its first two searches after loading are slow (TorchScript
optimising; the 2nd 2-s search took 3.5 s), once per game since lichess-bot
starts a fresh engine. 6 games at 0.5 s against l12wk_cos: +1 =2 −3, clean
(no crash, legal throughout); far too few to measure strength. **Not
measured at equal time against l12wk_cos before going live.**
**Stopped Nov 24, ~10:10 am** (`scancel 3978`, Jimmy's call, mid-game allowed)
to free coral11 for the speed profile. Over its ~12 h: rapid 2637 → 2647 (22
games), blitz 2510 → 2509 (3), classical 2564 → 2591 (5). Nothing queued.

From Nov 1, 2:55 pm (job 1424, cluster, C++ engine) the bot plays
**`l12wk_cos_final.pt`**: lich12 (a fresh 12×256 net with 3× policy / 2×
value heads, trained on old + new Lichess evals) fine-tuned on its own
weakness set (`data/weak_wk12_oldsame.bin`, 1.45M records from 55k games
against mix_best, itself and Stockfish; `label_all.py select --rule
old-same`), lr 1e-4 cosine to 1e-5. Measured before the switch: level with
mix_best head to head at equal time (50.0%, 1,000 games, 1,510 vs 1,600
sims); against Stockfish 1,500 nodes 48.3% vs mix_best's 46.8% on the same
day and openings, +10 Elo (−10 to +30) paired. About 6% slower than
mix_best on the cluster GPU. Backup of the mix_best config:
`~/lichess-bot/config.yml.bak-2026-11-01`.
**Extending the bot:** Slurm does not let users raise a running job's
time limit (`scontrol update ... TimeLimit` is denied). Instead (Nov 3):
queue the next bot job with `--dependency=afterany:OLD` and run
`bot_handover.sh OLD HH:MM` as a tiny CPU job; it polls Lichess's public
status API every 15 s and `scancel`s the old job at the first gap between
games (online, not playing, twice in a row), else leaves it to its limit.
Job 1424 handed over to **job 1533** at 11:09 am, between games; the new
job (48 h, to Nov 5 11:09 am) logs to `~/lichess-bot/logs/bot_l12wk_cos_2.out`.
Job 1533 ran out at its limit mid-game (move 36) on Nov 5, 11:09 am; the bot
was offline until Nov 6, ~10:25 am, when **job 1809** started it again (same
net and config, 7 days, to Nov 13), logging to `bot_l12wk_cos_3.out`.

**From Nov 10, 12:39 pm the bot plays `l10wk_cos_final.pt` on the new engine
code** (job 2701, coral12, 7 days to Nov 17, `-c 4 --mem=16G` because the
`torch` backend wants 3 cores of its own and holds a kept tree and a larger
cache; log `~/lichess-bot/logs/bot_l10wk_cos.out`). Config: `name:
"run_engine_v2cpp_new.sh"` (runs `v2cpp_new/v2cpp`, the Nov 9 code built on
the cluster), `Checkpoint: checkpoints/l10wk_cos_final.pt`, `Backend:
"torch"`; backup of the l12wk_cos config `config.yml.bak-2026-11-10`. The old
build stays at `v2cpp/v2cpp` (`run_engine_v2cpp.sh`). Why: l10wk_cos (l10h5 +
the wk12 weakness fine-tune) scored +19 (+8 to +30) against mix_best at 1 s a
move where l12wk_cos scored −3; `torch` led the old engine by ~+100 after 82
games at equal time (tree reuse: 54% of the tree carried over, ~1.9x the
search per move; both engines measured at 0.905 s a move), passed the cluster
checks (perft 7/7; default backend gives trees identical to the old build)
and two 1+1 clock games with pondering (no time losses, tree carried over on
every move). Pondering already gave the old engine part of this reuse, so the
Lichess gain should be smaller than the match's. **The handover stopped the
old job mid-game**: Lichess's status API showed the bot online but not
playing during a classical game (g4X50ESs, move ~25), so `bot_handover.sh`
cancelled it; the new job resumed the game within two minutes. Do not trust
the status check alone during long games.
Same day, 1:10 pm: **search caps raised to 3M a move / 2.4M pondering** (from
1M / 600k) in `v2cpp_bot/` (the Nov 9 code with only those two constants
changed), and `run_engine_v2cpp_new.sh` now runs `v2cpp_bot/v2cpp`
(`v2cpp_new/` stays as built for the torch-vs-live match). The cap is about
memory, not time: one 4M-sim torch search peaked at 9.75 GB, and at a ponder
hit the new code briefly holds two full trees (the old one is kept in case of
a ponder miss until the hit search has moved), so 3M is ~12.7 GB worst case in
the 16 GB job where 4M would be ~15.3 GB. Freeing `kept_tree` at ponderhit
would allow more.
**Stopped Nov 11, 11:20 am**, between games: root had drained coral09, 10 and
12 for a reboot (`sinfo` state `draining`, reason "need reboot"), and the bot's
7-day job was holding coral12. Stopped with `bot_stop.sh JOB HH:MM`, a stricter
`bot_handover.sh`: it also asks `api/user/Jimmy_inc3710/current-game` (public)
and cancels only when that game's status is no longer `started`, on two checks
15 s apart. Use it instead of the status API alone. Nothing is queued behind it.

**From Nov 13, ~11 pm the bot plays `gwA_final.pt`** on the same engine code
(job 2964, `-c 4 --mem=16G`, 7 days, log `~/lichess-bot/logs/bot_gwA.out`;
only `Checkpoint` changed, backup `config.yml.bak-2026-11-13`; ratings
unchanged since the Nov 11 row). gwA is l10h5_best fine-tuned by the wk12
recipe (`gw_ft.sh A`) on `data/weak_gw_oldsame.bin`, 1.64M positions from
64,800 games of l10h5_best at 800 sims against the six CCRL gauntlet engines at
three calibrated strengths each (Stockfish 19 depth 18 labels). At 1 s a move:
level with the two-stage version gwB (`gw_ft.sh B`, stem and blocks 1-9 frozen
first, `train_v2.py --freeze 9`): 49.7%, −2 (−19 to +15) over 1,000 games;
final over 1,000 games each (Nov 14): gwA vs mix_best **+18 (+2 to +35)**,
gwB vs mix_best +14 (−2 to +31), **gwA vs l10wk_cos exactly 50.0%, 0 (about
±16)**, +287 =426 −287. So the gauntlet data was worth as much as the wk12
data and no more, and the frozen first stage changed nothing; both weakness
sets give ~+15-20 over mix_best. First ~10 h on Lichess: rapid 2722 → 2732
over 16 games, blitz 2504 → 2511, classical 2556 → 2568; 18 wins, 1 loss, 4
draws; tracebacks only dropped connections.

**Bot stopped Nov 20 (afternoon), Jimmy's call, to free GPUs for the Gumbel
loop**: job 3318 (patched lichess-bot, l12wk_cos, from Nov 19 8:33 am) ended
between games by `bot_stop.sh 3318 23:59` (watcher job 3441); nothing queued
behind it. Since the stream patch: 63+ games, no time losses, rapid 2587 → 2634
by Nov 20 morning. c2 stopped the same time (`stop_run.sh c2`; last checkpoint
`nnue/runs/c2/c2-sb700`); c2d's decay continued. It stayed offline (Jimmy,
Nov 22) until Nov 23, 10:03 pm (cf6m_swa, above).

**From Nov 14, 1:30 pm the bot plays `l12wk_cos_final.pt` again**, Jimmy's
choice, on the same new engine code (`torch`, caps 3M / 2.4M): job 2986,
coral08, 7 days to Nov 21, log `~/lichess-bot/logs/bot_l12wk_cos_4.out`;
only `Checkpoint` changed, gwA config backed up as `config.yml.bak-2026-11-14`.
Handed over by `bot_stop.sh` (job 2987) between games, cleanly. l12wk_cos had
not played on the new code before. At 1 s a move it measured −3 against
mix_best where gwA and l10wk_cos measured +18 and +19.

From Oct 15 (job 966, cluster) the bot plays **`v3B_ep3.pt`**, the v3
net with the best score against mix_best (53.2%, +23, −1 to +47) but no
gain against Stockfish (48.8% vs mix_best's 49.2%, 1,100 games each).
Matchmaking settings unchanged. `~/lichess-bot/config.yml.bak-2026-10-15`
is the mix_best config. Stopped Oct 16, 8:51 am, after 39 games: rapid
2558 → 2539 over 26 games, blitz 2284 → 2294 (1), classical 2472 → 2481
(2), plus one game abandoned at move 3 by the stop (below), not yet
scored at the time. `config.yml` is back on mix_best.

From Oct 16, 7:50 pm (job 998, cluster, coral09) the bot runs **the C++
Citrus v2** (`run_engine_v2cpp.sh`, `v2cpp/`): the same mix_best net and
search settings, about **5x the search on the cluster** (7,000-11,900
nodes/s in its first games, against the Python bot's ~1,600-2,500 there,
where Python, not the GPU, was the limit). On CUDA it runs the net in
float32 while Python ran float16 under autocast, so it is not
bit-identical there (it is on the Mac's MPS). Backup of the previous config:
`~/lichess-bot/config.yml.bak-2026-10-16`. Started with `--wrap "cd
~/lichess-bot && exec ./.venv/bin/python lichess-bot.py"`, so the gentle
stop to try is `scancel --batch --signal=INT 998`. Its simulation caps
were raised the same evening (per move 300,000 -> 1,000,000, pondering
150,000 -> 600,000; `v2cpp/main.cpp`): the Python values were set for
~2,000 sims/s and at ~10,000 they cut searches off at ~30 s a move and
~15 s of pondering. Swapped in place by atomic rename while the bot ran,
since lichess-bot starts a fresh engine for every game. The 15% safety margin
on every move budget was replaced by a fixed 0.1 s at the same time (lag is
already covered by lichess-bot's move_overhead and the 30%-of-clock cap;
15% of a 24 s budget was 3.6 s of unused search a move). The starting speed
estimate went from Python's 1,500 to 10,000 sims/s too: lichess-bot starts a
fresh engine each game, so the first move of every game was being capped
at ~45% of its budget.

The last days on v2: Sep 16, rapid +28 =4 −18 (to 2215); Sep 17, rapid
+23 =1 −5 (to 2282, +67), blitz 7 wins from 7, classical +1 −1. Sep 16
probably includes some `lc0_best.pt` games from before the switch back to v2
that afternoon; Sep 17 is v2 alone.

The mix_best stint, Sep 29 – Oct 2, 158 games: rapid +155 over 123 games
(2282 → 2437), blitz +99 over 19 (2163 → 2262). Not one clean experiment —
three things changed during it: the net (mix_best, measured +62 Elo over
v2_best against Stockfish); the faster search from Sep 30 (~700 → 1,600–
2,500 nps on the cluster); and on Oct 2 the castling fix went live
partway through the day (that day: rapid +21 −8, +25). Classical is
meaningless here: a game was stopped midway against a lower-rated
opponent, and 24 games is still provisional-sized. The bot was stopped
Oct 2 to free its GPU. Its many losses on time were mostly
self-inflicted: stopping the job mid-game kills the engine while Lichess's
clock runs on. The bot's own log showed no game timeouts, only ~60
dropped event-stream connections (reconnected automatically).

The v2-final stint, Oct 4 – Oct 6: rapid **2437 → 2514 (+77) over 78
games**, passing 2500; blitz +19 over 11; classical 2419? → 2463 over 6,
no longer provisional. Rapid RD 45. All rapid games to date: 62% won, 6%
drawn, average opponent 2121. Mostly one setup throughout: a few games
on Oct 4 ran before pondering was switched on (job 353); everything since
(job 354) has the full v2 settings. It kept playing on the same settings
until Oct 7, when job 354 was stopped gently (2:08 pm, after its last game
finished): rapid 2514 → **2568** over 58 more games (**peak 2571**), blitz
+3 over 10, classical +9 over 3. Rapid RD still 45. All rapid games to
date: 63% won, 7% drawn, average opponent 2123.

**Stop the bot gently:** `scancel --full --signal=INT JOBID` sends the
Ctrl-C that makes lichess-bot stop taking challenges and finish its games
before exiting; plain `scancel` (or hitting `--time`) forfeits any game in
progress. **But `--full` only worked when no game was running** (Oct 7).
On Oct 16 a game was at move 3: `--full` delivers the signal to every
process in the job, including each game's own subprocess and engine, so
the game died at once ("Game over") and was abandoned on Lichess. The
Ctrl-C should reach only lichess-bot's main process. Tried Oct 17 and
**it did not help either**: job 998 had been started with `--wrap "cd
~/lichess-bot && exec ./.venv/bin/python lichess-bot.py"` and was stopped
with `scancel --batch --signal=INT 998` at move 13 of a game. lichess-bot
logged "Received SIGINT. Terminating client." and exited within 5 seconds,
leaving the game to run out on the clock. So this lichess-bot version does
not wait for running games on Ctrl-C at all; the only safe stop is between
games (turn matchmaking off or wait for a gap, then `scancel`). Restarting
the bot picks an unfinished game back up, which can rescue it. Also:
`--wrap` runs `/bin/sh`, where `source` does not exist.

Rows are only comparable if the bot ran on the same host. From Sep 15 it
runs on the cluster (`~/lichess-bot`, submitted with `sbatch --gres gpu`),
where its median speed was **~700 nps** — measured over 1,287 moves of v2 —
against ~1,700 on the Mac. Since the Sep 30 search optimisations it runs at
roughly 1,600–2,500 nps there. The GPU is not the limit; the single-threaded
Python search on one server core probably is. Games before Sep 15 were
played on the Mac with over twice the search, so they are not a fair
baseline for anything after.

---

## Things that have already gone wrong

Learn from these rather than rediscovering them.

**Training diverged to NaN.** float16 overflowed in the forward pass,
which `GradScaler` does not catch — it only guards gradients. The infinity
poisoned a BatchNorm `running_var`, and because BatchNorm uses *batch*
statistics while training and *running* statistics only when evaluating,
the training loss looked merely unimpressive while validation had been
broken for 19,000 steps. Fixed with **bfloat16** (same exponent range as
fp32), **gradient clipping at 1.0**, and a non-finite loss guard. The
lesson: if a validation number goes strange, stop immediately even when
training loss looks survivable.

**The Leela decoder was wrong three times, and my own tests passed every
time** because they encoded the same assumption as the code. Real data
found all three: a file mirroring that produced king-queen-swapped boards,
a promotion-spelling comparison, and castling written as king-takes-rook
(`e1h1`). Hence `convert_lc0.py --self-test`, which checks that every move
Leela gave visits to is legal in the decoded position. **Run it on any new
archive before converting.** It should report 100%.

**Virtualenvs break when Homebrew upgrades Python.** The symptom is
`init_fs_encoding: failed to get the Python codec`. Fix is
`brew reinstall python@3.12` then rebuild the venv. Use the same
interpreter for both venvs so they don't drift.

**Em-dashes.** Pasting commands sometimes turns `--sims` into `—sims`,
which is silently ignored and falls back to the default. The scripts echo
their parsed settings in the header — read it.

**The search counted draws that never happened.** It scored a position as
drawn as soon as a draw *could be claimed*, but chess.com does not claim
for you, so against a 3200 bot it steered into "draws" while the opponent
simply played on. The search now counts a draw only once it actually
occurs (threefold, fifty moves, insufficient material). The old rule is
still available as `search_v2.CLAIM_DRAWS = True` / `match_v2.py
--claim-draws`, but should not be used for play.

**The nets learned castling on an output the search never read.**
Lichess's database writes castling king-onto-rook (`e1h1`), and
`extract_evals.py` copied that text without checking it against the board,
so every net trained on `evals_d22.bin` learned castling at policy output
308 ("slide three squares east from e1"). python-chess hands the search
`e1g1`, output 307. Measured on mix4_best: 53% of the policy on castling in
a Ruy Lopez where the search saw 0.05% and played something else. Found
Oct 1. Fixed by looking castling up king-onto-rook in `policy_indices`
(`encoding_v2.CASTLE_ONTO_ROOK`, on by default; `match_v2.py
--old-castling` plays the old lookup for comparison) and by
converting python-chess's `e1g1` records to the same spelling in
`train_v2.expand`. The lesson, as with the Leela decoder: text from outside
is a claim, not a move — check it against the board.
**But it had not stopped the bot castling.** Over the same 1,114 match
games the old lookup castled 638 times (Stockfish 640), the fix 585. The
first batch at the root visits every legal move once whatever its prior
(the root has no visits yet, so the exploration term is zero for all of
them, and virtual loss pushes each pick onto the next move), and the value
head then rates castling on its merits. The broken prior only mattered
deeper in the tree. Worth remembering before predicting that a prior bug
will show up in play.

**The engine answered "no move" in a perpetual check and lost on time.**
On Nov 1 the bot was giving perpetual check to Ursus_bot (2876), eval 0.00,
when the C++ engine replied `bestmove 0000`: its root check copied
python-chess's `is_game_over(claim_draw=True)`, which calls a game over
once a draw *could be claimed*, including by a repetition one move away.
Lichess plays on until someone claims, lichess-bot had no move to send, and
the clock ran out. `v2cpp` and `uci_v2.py` now answer `0000` only when there
is no legal move; the search already handled a repeated root. Tested on the
game's position (old binary `0000`, new `Qh8+`). The lesson, as with
claimed draws in the search: a rule from python-chess is a claim about
chess, not about what the server does.

**`srun` dies with the SSH session.** Use `sbatch` for anything long.

**The bot forfeited 52 games on time from Nov 14 to 19** (rapid 2732 → 2587),
each with minutes on its clock, some on move 1. Not the engine: lichess-bot
(v2026.8.9.2) left a game whenever its per-game event stream ended
(`StopIteration`), and after a `ReadTimeout` kept reading the dead stream,
which then ended the same way; it logged "Game over" while the game went on.
Patched Nov 19 in `~/lichess-bot/lib/lichess_bot.py` (backup
`lichess_bot.py.bak-2026-11-19`): if the game is not over and still active,
open a new stream; its first line (`gameFull`) is fed to the loop as the
gameState inside it (`reconnected_stream`). The log says "Game stream for …
ended (…); reconnecting" each time. A lichess-bot upgrade would overwrite
this. The lesson: check *how* games are lost (Lichess's export gives
`status: outoftime` and clocks), not just the rating.

**A full disk truncated c1's final save without an error** (Nov 18): bullet
prints a failed `raw.bin` / `quantised.bin` write and carries on, so
`c1-sb400` had a 0-byte net and the job looked finished. The optimiser's
`weights.bin` was whole; `train --resume DIR --save-quantised FILE` rebuilt
the net (engine check PASS). A full checkpoint needs ~2.5 GB free: check
`quota -s` before long runs reach a save, and look at file sizes after.

---

## Worth doing next

Roughly in order of expected value.

**Measure lc0_best against v2_best.** 100 games at 325 nodes, 400 sims,
same as the baseline. Nothing else should be decided before this, because
validation metrics have misled on this project before.

**Squeeze-and-excitation blocks.** Lc0 added these and measured a real
gain. Cheap in parameters, no disruption to the data pipeline. Best
effort-to-benefit ratio available.

**A WDL value head** — separate win, draw and loss outputs instead of one
tanh scalar. A position that is +1.5 but drawish differs from +1.5 and
winning, and a scalar cannot say so. This targets the conversion weakness
directly.

**History planes.** Lc0 feeds 8 positions, 112 planes. This net sees one.
Every Leela record already contains the history and `convert_lc0.py`
throws seven-eighths of it away. Biggest structural gap, biggest change.

**Targeted endgame data.** Generate rook and minor-piece endgame positions,
label with deep Stockfish, fine-tune. Directly aimed at the known weakness.

**Self-play as a weakness detector, not a teacher.** Play the net against
itself, log positions with large evaluation swings or big Stockfish
disagreements, label those with Stockfish, fine-tune. Full self-play RL is
not viable — Python MCTS caps at ~135 games/hour/GPU against AlphaZero's
44 million games — but using it to *find* bad positions is cheap and aims
at the right target.

**More Leela data.** `fetch_lc0.py` only walks the top-level archives.
The `test80/`, `test90/`, `test91/` directories hold far more, and the
download-convert-delete loop scales to them without needing more disk.
