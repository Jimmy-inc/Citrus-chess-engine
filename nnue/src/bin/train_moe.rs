//! c2-moe: a mixture of experts on the frontier NNUE (sketch, Nov 17).
//!
//! Jimmy's committee idea: several expert evaluators and a "master" gate
//! that decides, position by position, how much to trust each (Jacobs,
//! Jordan, Nowlan & Hinton 1991, "Adaptive mixtures of local experts").
//!
//! What stays as c1 (train.rs): the inputs (K32H3 + threats + pawn pairs) and
//! the shared accumulator, 1024 per view, pairwise -> l0 (1024). That part is
//! most of the cost of an evaluation, so the experts share it.
//!
//! What is new, per layer stack b = (pieces - 1) / 4:
//!
//!   K experts, each c1's head:  l0 -> 16, [x, x^2] -> 32 -> 32 -> 1 (a logit)
//!   gate:                       l0 -> K logits, bounded to (-4, 4), softmax
//!   output = sum_k gate_k * expert_k    (a weighted eval, in logit units)
//!
//! The gate reads the same accumulator as the experts, so it sees everything
//! the net sees, threats included: "volatile" positions are visible to it.
//! The K experts' first layers are one matrix (l0 -> 8 stacks x K x 16), so
//! the engine pays one larger L1 (64 + 4 outputs instead of 16), not K nets.
//!
//! Training makes the experts different (otherwise a committee of the same
//! opinion adds nothing). Besides the main loss on the blended output, each
//! expert gets an auxiliary loss, weight AUX, on its own output against its
//! own target, with its own per-position emphasis:
//!
//!   expert 0  "evaluator"   target = the engine eval alone (WDL 0)
//!   expert 1  "results"     target = mostly the game result (WDL 0.6)
//!   expert 2  "endgames"    the main target, weighted x3 with <= 12 pieces,
//!                           x1/3 otherwise
//!   expert 3  "tactics"     the main target, weighted x3 when 3+ pieces are
//!                           attacked by something cheaper, x1/3 when none are
//!
//! and a load-balancing loss (weight BALANCE; Shazeer et al. 2017) pushes the
//! batch-average gate towards 1/K each, so the gate cannot collapse onto one
//! expert. It balances use over the batch, not within a position, so the gate
//! is still free to pick one expert per position.
//!
//! The main loss is the same as c1's, so c2-moe and c1 are directly
//! comparable; the auxiliary weight decays from AUX to 0 over the run (the
//! experts start out specialised, then the blend is what is optimised).
//!
//! Sizes are options, for Jimmy's question of where capacity belongs - in the
//! gate (deciding whom to trust) or in the experts (their own judgement):
//!   --experts K      number of experts (default 4; 1 with --aux 0 is c1's
//!                    architecture exactly: the control)
//!   --l2 N --l3 N    each expert's widths (default 16 / 32, c1's)
//!   --gate-hidden H  0: the gate is one linear layer (default); H > 0: a
//!                    hidden layer of H (CReLU) first - a "bigger leader"
//!   --gate-shared    one gate for all piece counts (smaller) instead of one
//!                    per layer stack
//! Roles cycle with K: expert x has role x % 4 (evaluator, results, endgames,
//! tactics).
//!
//! Validation: --val FILE ("fen | score | result" lines, white-relative, from
//! `featdump --val` on a file kept out of training with --exclude). After
//! every --val-every superbatches the net is evaluated on all of it and the
//! squared error (in win-probability terms) printed against three targets:
//! the eval alone, the result alone, and the c1 blend at WDL 0.3. Same file
//! for every run = comparable numbers.
//!
//! Schedules: --schedule cosine (default; --superbatches is the end) or
//! --schedule wsd, warmup-stable-decay: after --warmup batches the learning
//! rate stays at --lr with no end, so a run trains until it is stopped; then
//! --decay K (with --resume) cools it from --lr to --lr-end, linearly over K
//! superbatches, for the finished net. WSD uses a constant WDL (--wdl).
//!
//! Open-ended runs (train_moe_forever.sh): --resume DIR --start-sb N continues
//! from a checkpoint; only the latest full checkpoint is kept (--save-every),
//! plus a quantised copy every --keep-every superbatches in OUT/nets/;
//! --max-hours H saves and exits cleanly before the job's time limit.
//!
//! R0-R3 (Nov 17, 4B positions each, cosine): R3's shape (4 experts 32/64,
//! one shared linear gate) had the lowest validation error throughout, ~2%
//! below the single-head control R0. Engine side not written.

use std::sync::Arc;

use bullet_lib::{
    game::formats::bulletformat::ChessBoard,
    trainer::schedule::{
        lr::{self, LrScheduler},
        wdl::{self, WdlScheduler},
    },
    value::save::save_to_checkpoint,
};
use bullet_trainer::{
    model::{
        DenseInput, InitSettings, ModelDefinition, ModelInputs, ModelInputsMapper, ModelWeights, SavedFormat,
        SparseInput,
    },
    optimiser::{
        adam::{AdamW, AdamWParams},
        Optimiser,
    },
    reader::{DataReader, ReadMapLoader},
    run::{train, DefaultDevice, Step, TrainingSchedule, TrainingSteps},
};
use citrus_nnue::{
    board::{flip_view, stm_bitboards, BISHOP, BLACK, KNIGHT, PAWN, QUEEN, ROOK, WHITE},
    features::{Features, K32H3_INPUTS, K32H3_MAX, PP_MAX, THREAT_INPUTS, THREAT_MAX},
    stream::{read_sources, Filter, HfStream},
};
use montyformat::chess::Attacks;

const L1: usize = 1024;
const STACKS: usize = 8;
const ROLES: usize = 4;
const TP_INPUTS: usize = THREAT_INPUTS + citrus_nnue::features::PP_INPUTS;
const TP_MAX: usize = THREAT_MAX + PP_MAX;

const Q0: i16 = 255;
const Q1: i16 = 128;
const Q: i16 = 64;
const FT_SHIFT: usize = 8;
const FT_SHIFT_SCALE: f32 = Q0 as f32 / ((1 << FT_SHIFT) as f32);
const I8_RANGE: f32 = i8::MAX as f32 / (Q1 as f32);
const L1_RANGE: f32 = I8_RANGE * FT_SHIFT_SCALE * FT_SHIFT_SCALE;
const TP_RANGE: f32 = i8::MAX as f32 / (Q0 as f32);

// targets: [main, one per role]; aux weights: one per role
type InputTy =
    ((((((SparseInput, SparseInput), SparseInput), SparseInput), SparseInput), DenseInput<f32>), DenseInput<f32>);

#[derive(Clone)]
struct Reader(HfStream);
impl DataReader<ChessBoard> for Reader {
    fn read_chunks<F: FnMut(&[ChessBoard]) -> bool>(&self, _skip: usize, f: F) {
        self.0.run(f);
    }
}

fn arg<T: std::str::FromStr>(a: &[String], key: &str, d: T) -> T {
    a.iter().position(|x| x == key).map(|i| a[i + 1].parse().ok().expect(key)).unwrap_or(d)
}
fn opt(a: &[String], key: &str) -> Option<String> {
    a.iter().position(|x| x == key).map(|i| a[i + 1].clone())
}

fn stack_bucket(pos: &ChessBoard) -> i32 {
    ((pos.occ().count_ones() - 1) / 4) as i32
}

/// Pieces attacked by something cheaper (either side): a cheap "volatility"
/// measure for the tactics expert's emphasis. Kings excluded both ways.
fn volatility(bbs: &[u64; 8]) -> u32 {
    const VALUE: [u32; 6] = [1, 3, 3, 5, 9, 100];
    let occ = bbs[WHITE] | bbs[BLACK];
    let mut n = 0;
    for side in [WHITE, BLACK] {
        let theirs = bbs[side ^ 1];
        for slot in PAWN..=QUEEN {
            let mut pcs = bbs[side] & bbs[slot];
            while pcs != 0 {
                let sq = pcs.trailing_zeros() as usize;
                pcs &= pcs - 1;
                let att = match slot {
                    PAWN => Attacks::pawn(sq, side),
                    KNIGHT => Attacks::knight(sq),
                    BISHOP => Attacks::bishop(sq, occ),
                    ROOK => Attacks::rook(sq, occ),
                    _ => Attacks::queen(sq, occ),
                };
                let mut hit = att & theirs;
                while hit != 0 {
                    let t = hit.trailing_zeros() as usize;
                    hit &= hit - 1;
                    let tslot = (PAWN..=QUEEN).find(|&s| bbs[s] >> t & 1 == 1);
                    if let Some(ts) = tslot {
                        if VALUE[ts - PAWN] > VALUE[slot - PAWN] {
                            n += 1;
                        }
                    }
                }
            }
        }
    }
    n
}

fn fill(feats: &Features, bbs: &[u64; 8], tp: &mut [i32], k: &mut [i32]) {
    let mut n = 0;
    feats.threats(bbs, |i| {
        tp[n] = i as i32;
        n += 1;
    });
    feats.pawn_pairs(bbs, |i| {
        tp[n] = (THREAT_INPUTS + i) as i32;
        n += 1;
    });
    if n < TP_MAX {
        tp[n] = -1;
    }
    let mut m = 0;
    feats.k32h3(bbs, |i| {
        k[m] = i as i32;
        m += 1;
    });
    if m < K32H3_MAX {
        k[m] = -1;
    }
}

fn make_mapper(
    inputs: &ModelInputs<InputTy>,
    feats: Arc<Features>,
    scale: f32,
    wdl: impl WdlScheduler,
) -> ModelInputsMapper<ChessBoard> {
    ModelInputsMapper::build(
        inputs,
        move |pos, step, ((((((stm_tp, ntm_tp), stm_k), ntm_k), bucket), targets), auxw)| {
            let stm = stm_bitboards(pos);
            fill(&feats, &stm, stm_tp, stm_k);
            fill(&feats, &flip_view(stm), ntm_tp, ntm_k);
            bucket[0] = stack_bucket(pos);

            let result = f32::from(pos.result) / 2.0;
            let score = 1.0 / (1.0 + (f32::from(-pos.score) / scale).exp());
            let lambda = wdl.blend(step.batch(), step.superbatch(), step.final_superbatch());
            let main = lambda * result + (1.0 - lambda) * score;
            targets[0] = main;
            targets[1] = score; // role 0, evaluator
            targets[2] = 0.6 * result + 0.4 * score; // role 1, results
            targets[3] = main; // role 2, endgames
            targets[4] = main; // role 3, tactics

            let pieces = pos.occ().count_ones();
            let vol = volatility(&stm);
            auxw[0] = 1.0;
            auxw[1] = 1.0;
            auxw[2] = if pieces <= 12 { 3.0 } else { 1.0 / 3.0 };
            auxw[3] = if vol >= 3 { 3.0 } else if vol == 0 { 1.0 / 3.0 } else { 1.0 };
        },
    )
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let name: String = arg(&a, "--name", "c2moe".to_string());
    let out: String = arg(&a, "--out", "/tmp/UTORID/nnue_runs".to_string());
    let superbatches: usize = arg(&a, "--superbatches", 400);
    let sb_positions: usize = arg(&a, "--sb-positions", 100_000_000);
    let batch: usize = arg(&a, "--batch", 65_536);
    let lr_start: f32 = arg(&a, "--lr", 1e-3);
    let lr_end: f32 = arg(&a, "--lr-end", 1e-5);
    let warmup: usize = arg(&a, "--warmup", 1000);
    let wdl_start: f32 = arg(&a, "--wdl", 0.2);
    let wdl_end: f32 = arg(&a, "--wdl-end", 0.4);
    let scale: f32 = arg(&a, "--scale", 400.0);
    let aux: f32 = arg(&a, "--aux", 0.25);
    let balance: f32 = arg(&a, "--balance", 0.01);
    let save_every: usize = arg(&a, "--save-every", 20);
    let schedule: String = arg(&a, "--schedule", "cosine".to_string());
    let wsd = schedule == "wsd";
    let decay: usize = arg(&a, "--decay", 0);
    let resume = opt(&a, "--resume");
    let start_sb: usize = arg(&a, "--start-sb", 1);
    let keep_every: usize = arg(&a, "--keep-every", 0);
    let max_hours: f64 = arg(&a, "--max-hours", f64::MAX);
    let k: usize = arg(&a, "--experts", 4);
    let l2: usize = arg(&a, "--l2", 16);
    let l3: usize = arg(&a, "--l3", 32);
    let gate_hidden: usize = arg(&a, "--gate-hidden", 0);
    let gate_shared = a.iter().any(|x| x == "--gate-shared");
    let val_every: usize = arg(&a, "--val-every", 5);
    let val: Vec<ChessBoard> = opt(&a, "--val")
        .map(|p| {
            std::fs::read_to_string(&p)
                .unwrap()
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| l.parse().unwrap_or_else(|_| panic!("bad line in {p}: {l}")))
                .collect()
        })
        .unwrap_or_default();
    let val_max: usize = arg(&a, "--val-max", 50_000);
    // --eval-only (with --resume): validation and gate statistics, then exit
    let eval_only = a.iter().any(|x| x == "--eval-only");
    // --eval-fens FILE (with --resume): the float network's output and gate
    // weights for each FEN, then exit - the reference for the engine
    let eval_fens = opt(&a, "--eval-fens");
    let val: Vec<ChessBoard> = val.into_iter().take(val_max).collect();
    let exclude = opt(&a, "--exclude");
    let seed: u64 = arg(&a, "--seed", 1);
    let sources = match opt(&a, "--file") {
        Some(f) => vec![f],
        None => read_sources(&arg(&a, "--sources", "data/sources.txt".to_string())),
    };
    let sources: Vec<String> =
        sources.into_iter().filter(|s| exclude.as_ref().map_or(true, |x| !s.contains(x.as_str()))).collect();
    println!(
        "c2-moe {name}: {} experts {}x{}, gate {} {} | aux {aux} balance {balance} | {} sources | {} validation positions",
        k,
        l2,
        l3,
        if gate_hidden > 0 { format!("1024->{gate_hidden}->{k}") } else { format!("1024->{k}") },
        if gate_shared { "shared" } else { "per stack" },
        sources.len(),
        val.len()
    );
    let stream = HfStream {
        sources,
        streams: arg(&a, "--streams", 4),
        decoders: arg(&a, "--decoders", 3),
        buffer_positions: arg(&a, "--buffer", 1 << 25),
        filter: Filter { keep: arg(&a, "--keep", 0.5), ..Filter::default() },
        // a different data order after a resume, not a replay of the start
        seed: seed ^ (start_sb as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        stats: Default::default(),
        break_every: 0,
    };

    let feats = Arc::new(Features::new());
    let inputs = ModelInputs::default()
        .add_sparse("stm/tp", (TP_INPUTS, 1), TP_MAX)
        .add_sparse("ntm/tp", (TP_INPUTS, 1), TP_MAX)
        .add_sparse("stm/k", (K32H3_INPUTS, 1), K32H3_MAX)
        .add_sparse("ntm/k", (K32H3_INPUTS, 1), K32H3_MAX)
        .add_sparse("buckets", (STACKS, 1), 1)
        .add_dense("targets", (ROLES + 1, 1))
        .add_dense("auxw", (ROLES, 1));

    // The auxiliary weight is fixed when the graph is built; decaying it over
    // the run would need it as an input (TODO: pass it per batch like WDL).
    let defn = ModelDefinition::build(
        &inputs,
        |builder, ((((((stm_tp, ntm_tp), stm_k), ntm_k), buckets), targets), auxw)| {
            // shared accumulator, exactly as c1
            let l0_tp = builder.new_affine("l0/tp/", TP_INPUTS, L1);
            let l0f = builder.new_weights("l0/fac", (L1, 768), InitSettings::Zeroed);
            let k_init = InitSettings::Normal { mean: 0.0, stdev: (2f32 / 32.0).sqrt() };
            let mut l0_k = builder.new_weights("l0/k", (L1, K32H3_INPUTS), k_init);
            l0_k = l0_k + l0f.repeat(K32H3_INPUTS / 768);
            let ft = |tp, k, s, e| (l0_tp.slice(s, e).forward(tp) + l0_k.slice_rows(s, e).matmul(k)).crelu();
            let stm_h = ft(stm_tp, stm_k, 0, L1 / 2) * ft(stm_tp, stm_k, L1 / 2, L1);
            let ntm_h = ft(ntm_tp, ntm_k, 0, L1 / 2) * ft(ntm_tp, ntm_k, L1 / 2, L1);
            let l0 = stm_h.concat(ntm_h);

            // all experts' first layers in one matrix: rows [stack][expert][l2]
            let l1 = builder.new_affine("l1/", L1, STACKS * k * l2);
            let l1_out = l1.forward(l0).select(buckets);

            // the gate ("team leader"): K logits, per stack or shared, with an
            // optional hidden layer; bounded to (-4, 4) so exp is safe
            let per = if gate_shared { 1 } else { STACKS };
            let z = if gate_hidden > 0 {
                let g1 = builder.new_affine("gate1/", L1, per * gate_hidden);
                let g2 = builder.new_affine("gate2/", gate_hidden, per * k);
                let h = g1.forward(l0);
                let h = if gate_shared { h } else { h.select(buckets) };
                let z = g2.forward(h.crelu());
                if gate_shared { z } else { z.select(buckets) }
            } else {
                let z = builder.new_affine("gate/", L1, per * k).forward(l0);
                if gate_shared { z } else { z.select(buckets) }
            };
            let z = (z * 0.25).sigmoid() * 8.0 - 4.0;
            let e = z.exp();
            let g = e * e.reduce_sum_rows().abs_pow(-1.0).broadcast_across_rows(k);

            // the experts
            let mut experts = Vec::new();
            for x in 0..k {
                let w2 = builder.new_affine(&format!("e{x}/l2/"), l2 * 2, STACKS * l3);
                let w3 = builder.new_affine(&format!("e{x}/l3/"), l3, STACKS);
                let h = l1_out.slice_rows(x * l2, (x + 1) * l2);
                let h2 = h.concat(h.abs_pow(2.0)).crelu();
                let h3 = w2.forward(h2).select(buckets).crelu();
                experts.push(w3.forward(h3).select(buckets));
            }
            let mut ev = experts[0];
            for &o in &experts[1..] {
                ev = ev.concat(o);
            }

            // blended output (logit units; x scale = centipawns)
            let out = (g * ev).reduce_sum_rows();
            let main_loss = out.sigmoid().squared_error(targets.slice_rows(0, 1));
            // each expert's auxiliary loss against its role's target and emphasis
            let mut aux_loss = None;
            for x in 0..k {
                let r = 1 + x % ROLES;
                let term = experts[x].sigmoid().squared_error(targets.slice_rows(r, r + 1))
                    * auxw.slice_rows(r - 1, r);
                aux_loss = Some(match aux_loss { None => term, Some(t) => t + term });
            }
            let per_position = main_loss + aux_loss.unwrap() * aux;
            // batch-average gate use against 1/K each, scaled to the batch
            let usage = g.reduce_sum_batch() / batch as f32;
            let balance_loss = (usage - 1.0 / k as f32).abs_pow(2.0).reduce_sum_rows() * (balance * batch as f32);
            let loss = per_position.reduce_sum_batch() + balance_loss;

            (Some(loss), vec![("output".to_string(), out), ("gate".to_string(), g)])
        },
    );

    let weights = ModelWeights::new(&defn, seed);
    let device = DefaultDevice::new(0).unwrap();
    let mut evaluator = bullet_trainer::model::ModelEvaluator::new(&defn, device.clone()).unwrap();
    let mut optimiser = Optimiser::<_, AdamW<_>>::new(defn, weights, device.clone(), AdamWParams::default()).unwrap();
    let ft_clip = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
    optimiser.set_params_for_weight("l0/fac", ft_clip);
    optimiser.set_params_for_weight("l0/k", ft_clip);
    let tp_clip = AdamWParams { max_weight: TP_RANGE, min_weight: -TP_RANGE, ..Default::default() };
    optimiser.set_params_for_weight("l0/tp/w", tp_clip);
    let l1_clip = AdamWParams { max_weight: L1_RANGE, min_weight: -L1_RANGE, ..Default::default() };
    optimiser.set_params_for_weight("l1/w", l1_clip);
    if gate_hidden > 0 {
        optimiser.set_params_for_weight("gate1/w", l1_clip);
    } else {
        optimiser.set_params_for_weight("gate/w", l1_clip);
    }
    if let Some(dir) = &resume {
        optimiser.load_from_checkpoint(&format!("{dir}/optimiser_state")).unwrap();
        println!("resumed from {dir}, starting at superbatch {start_sb}");
    }

    // Same as c1 for the shared part; the gate quantised like L1 (it reads the
    // same uint8 input); each expert's L2/L3 like c1's.
    let mut saved_format = vec![
        SavedFormat::id("l0/k")
            .transform(|weights, values| {
                let fac = weights.get("l0/fac").values.f32().repeat(K32H3_INPUTS / 768);
                values.iter().zip(fac).map(|(&a, b)| a + b).collect()
            })
            .round()
            .quantise::<i16>(Q0),
        SavedFormat::id("l0/tp/w").round().quantise::<i8>(Q0),
        SavedFormat::id("l0/tp/b").round().quantise::<i16>(Q0),
    ];
    let first_layers: Vec<&str> = if gate_hidden > 0 { vec!["l1", "gate1"] } else { vec!["l1", "gate"] };
    for id in first_layers {
        saved_format.push(
            SavedFormat::id(&format!("{id}/w"))
                .transform(|_, values| values.iter().map(|f| f / (FT_SHIFT_SCALE * FT_SHIFT_SCALE)).collect())
                .round()
                .quantise::<i8>(Q1),
        );
        saved_format.push(SavedFormat::id(&format!("{id}/b")).round().quantise::<i32>(i32::from(Q) * 256));
    }
    if gate_hidden > 0 {
        saved_format.push(SavedFormat::id("gate2/w").round().quantise::<i32>(i32::from(Q)));
        saved_format.push(SavedFormat::id("gate2/b").round().quantise::<i32>(i32::from(Q).pow(3)));
    }
    for x in 0..k {
        saved_format.push(SavedFormat::id(&format!("e{x}/l2/w")).round().quantise::<i32>(i32::from(Q)));
        saved_format.push(SavedFormat::id(&format!("e{x}/l2/b")).round().quantise::<i32>(i32::from(Q).pow(3)));
        saved_format.push(SavedFormat::id(&format!("e{x}/l3/w")).round().quantise::<i32>(i32::from(Q)));
        saved_format.push(SavedFormat::id(&format!("e{x}/l3/b")).round().quantise::<i32>(i32::from(Q).pow(4)));
    }

    std::fs::create_dir_all(&out).unwrap();
    let bps = (sb_positions / batch).max(1);
    let (end_sb, lr_schedule): (usize, Box<dyn Fn(Step) -> f32>) = if wsd && decay > 0 {
        // cool-down: linear from --lr to --lr-end over `decay` superbatches
        (
            start_sb + decay - 1,
            Box::new(move |s: Step| {
                let done = (s.superbatch() - start_sb) * bps + s.batch();
                let t = (done as f32 / (decay * bps) as f32).min(1.0);
                lr_start + (lr_end - lr_start) * t
            }),
        )
    } else if wsd {
        // stable: constant after warmup, no end
        (
            1_000_000,
            Box::new(move |s: Step| {
                if s.superbatch() == 1 && s.batch() < warmup {
                    lr_start * (s.batch() + 1) as f32 / warmup as f32
                } else {
                    lr_start
                }
            }),
        )
    } else {
        (
            superbatches,
            lr::Warmup {
                inner: lr::CosineDecayLR { initial_lr: lr_start, final_lr: lr_end, final_superbatch: superbatches },
                warmup_batches: warmup,
            }
            .boxed(),
        )
    };
    println!(
        "schedule {schedule}{}: superbatches {start_sb}..{end_sb}, lr {lr_start}{}",
        if decay > 0 { format!(" (decay over {decay})") } else { String::new() },
        if wsd && decay == 0 { " constant".to_string() } else { format!(" -> {lr_end}") }
    );
    let train_mapper = if wsd {
        make_mapper(&inputs, feats.clone(), scale, wdl::ConstantWDL { value: wdl_start })
    } else {
        make_mapper(&inputs, feats.clone(), scale, wdl::LinearWDL { start: wdl_start, end: wdl_end })
    };
    let val_mapper = make_mapper(&inputs, feats.clone(), scale, wdl::ConstantWDL { value: 0.0 });
    let pool = bullet_trainer::run::HostPool::new(device.clone());
    if let Some(path) = &eval_fens {
        evaluator.load_device_weights(optimiser.weights()).unwrap();
        for fen in std::fs::read_to_string(path).unwrap().lines().filter(|l| !l.trim().is_empty()) {
            let fen = fen.split('|').next().unwrap().trim();
            let pos: ChessBoard = format!("{fen} | 0 | 0.5").parse().unwrap();
            let inputs = val_mapper.map(&pool, &[pos], Default::default(), 1).unwrap().to_device(&device).unwrap();
            let res = evaluator.evaluate(&inputs).unwrap();
            let o = res.get("output").unwrap().to_host().unwrap().f32().to_vec()[0];
            let g = res.get("gate").unwrap().to_host().unwrap().f32().to_vec();
            let gs: Vec<String> = g.iter().map(|x| format!("{x:.4}")).collect();
            println!("EVAL {o:.6} {}", gs.join(" "));
        }
        return;
    }
    let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
    let mut validate = |optimiser: &Optimiser<_, AdamW<_>>, sb: usize| {
        if val.is_empty() {
            return;
        }
        evaluator.load_device_weights(optimiser.weights()).unwrap();
        let (mut e_eval, mut e_result, mut e_blend) = (0f64, 0f64, 0f64);
        // gate statistics by kind of position: all, quiet (nothing attacked by
        // anything cheaper, > 12 pieces), tactical (3+ such attacks), endgame
        // (<= 12 pieces); mean weight per expert, and the mean of the largest
        // weight (1/K = no preference, 1 = always one expert)
        let mut gsum = vec![vec![0f64; k]; 4];
        let mut gmax = [0f64; 4];
        let mut gn = [0usize; 4];
        // bullet's evaluator is compiled for one position at a time
        // (ModelEvaluator::new lowers the graph with batch size 1)
        let t0 = std::time::Instant::now();
        for pos in &val {
            let inputs = val_mapper.map(&pool, std::slice::from_ref(pos), Default::default(), 1).unwrap().to_device(&device).unwrap();
            let res = evaluator.evaluate(&inputs).unwrap();
            let outs = res.get("output").unwrap().to_host().unwrap().f32().to_vec();
            let gate = res.get("gate").unwrap().to_host().unwrap().f32().to_vec();
            {
                let pieces = pos.occ().count_ones();
                let vol = volatility(&stm_bitboards(pos));
                let mut cats = vec![0];
                if pieces <= 12 {
                    cats.push(3);
                } else if vol == 0 {
                    cats.push(1);
                }
                if vol >= 3 {
                    cats.push(2);
                }
                let mx = gate.iter().cloned().fold(0f32, f32::max) as f64;
                for c in cats {
                    gn[c] += 1;
                    gmax[c] += mx;
                    for (x, g) in gate.iter().enumerate().take(k) {
                        gsum[c][x] += *g as f64;
                    }
                }
                let o = outs[0];
                let p = sigmoid(o) as f64;
                let score = sigmoid(f32::from(pos.score) / scale) as f64;
                let result = f64::from(pos.result) / 2.0;
                e_eval += (p - score).powi(2);
                e_result += (p - result).powi(2);
                e_blend += (p - (0.3 * result + 0.7 * score)).powi(2);
            }
        }
        let n = val.len() as f64;
        println!(
            "validation sb {sb}: eval {:.6}  result {:.6}  blend0.3 {:.6}  ({} positions, {:.0} s)",
            e_eval / n,
            e_result / n,
            e_blend / n,
            val.len(),
            t0.elapsed().as_secs_f64()
        );
        if k > 1 {
            let mut line = format!("gate sb {sb}:");
            for (c, label) in ["all", "quiet", "tactical", "endgame"].iter().enumerate() {
                let m = gn[c].max(1) as f64;
                let w: Vec<String> = gsum[c].iter().map(|x| format!("{:.3}", x / m)).collect();
                line += &format!("  {label} ({}) [{}] max {:.3} |", gn[c], w.join(" "), gmax[c] / m);
            }
            println!("{line}");
        }
    };
    let (loss_sum, loss_n) = (std::cell::Cell::new(0f64), std::cell::Cell::new(0usize));
    // once before training: fails fast if validation is broken, and gives
    // the untrained baseline
    validate(&optimiser, start_sb - 1);
    if eval_only {
        return;
    }
    let started = std::time::Instant::now();
    let mut previous: Option<String> = resume.clone();
    train(
        &mut optimiser,
        TrainingSchedule {
            steps: TrainingSteps {
                batch_size: batch,
                batches_per_superbatch: (sb_positions / batch).max(1),
                start_superbatch: start_sb,
                end_superbatch: end_sb,
            },
            lr_schedule,
            log_rate: 64,
            track_grad_norms: false,
        },
        ReadMapLoader::new(Reader(stream), train_mapper, 3),
        |_, _, loss| {
            loss_sum.set(loss_sum.get() + f64::from(loss));
            loss_n.set(loss_n.get() + 1);
        },
        |optimiser, step| {
            let sb = step.superbatch();
            println!("train sb {sb}: loss {:.6}", loss_sum.get() / loss_n.get().max(1) as f64);
            loss_sum.set(0.0);
            loss_n.set(0);
            if sb.is_multiple_of(val_every) || sb == step.final_superbatch() {
                validate(optimiser, sb);
            }
            let out_of_time = started.elapsed().as_secs_f64() / 3600.0 > max_hours;
            if sb.is_multiple_of(save_every) || sb == step.final_superbatch() || out_of_time {
                let path = format!("{out}/{name}-sb{sb}");
                save_to_checkpoint(optimiser, &saved_format, &path);
                println!("saved {path}");
                if keep_every > 0 && (sb.is_multiple_of(keep_every) || sb == step.final_superbatch()) {
                    std::fs::create_dir_all(format!("{out}/nets")).unwrap();
                    let net = format!("{out}/nets/{name}-sb{sb}.bin");
                    std::fs::copy(format!("{path}/quantised.bin"), &net).unwrap();
                    println!("kept {net}");
                }
                // only the latest full checkpoint (~2.5 GB with AdamW state) is kept
                // (only this run's own: a cool-down never deletes the stable
                // checkpoint it started from)
                if let Some(old) = previous.replace(path.clone()) {
                    if old != path && old.starts_with(&format!("{out}/{name}-sb")) {
                        let _ = std::fs::remove_dir_all(&old);
                    }
                }
            }
            if out_of_time {
                println!("--max-hours {max_hours} reached after superbatch {sb}: stopping cleanly");
                std::process::exit(0);
            }
        },
    )
    .unwrap();
}
