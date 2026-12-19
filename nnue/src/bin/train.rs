//! Citrus NNUE trainer (bullet, CUDA).
//!
//! Network, per perspective (side to move, other side):
//!
//!   K32H3 (73,728 + 768 factoriser) ──┐
//!                                     ├─ 1024, CReLU, pairwise product -> 512
//!   Full_Threats + PP_3Wide (64,368) ─┘
//!
//!   [512 stm | 512 ntm] -> layer stack chosen by piece count (8):
//!     1024 -> 16, then [x, x^2] CReLU -> 32 -> 32 CReLU -> 1
//!
//! The structure, activations and quantisation follow bullet's
//! examples/advanced (Pawnocchio's relabeller net) with our inputs; the
//! inputs are Stockfish's (see features.rs, checked index for index against
//! nnue-pytorch). Positions stream from HuggingFace (stream.rs).
//!
//! Usage (on a GPU node; see train.sh):
//!   train --name NAME --out DIR [--sources data/sources.txt | --file X.binpack]
//!         [--superbatches 20] [--sb-positions 100000000] [--batch 65536]
//!         [--lr 1e-3] [--lr-end 1e-5] [--warmup 1000] [--wdl 0.2] [--wdl-end 0.4]
//!         [--scale 400] [--save-every 5] [--keep 0.5] [--streams 4] [--decoders 3]
//!         [--map-threads 3] [--buffer 33554432] [--seed 1]

use std::sync::Arc;

use bullet_lib::{
    game::formats::bulletformat::ChessBoard,
    trainer::schedule::{
        lr::{self, LrScheduler},
        wdl::{self, WdlScheduler},
    },
    value::save::{save_quantised, save_to_checkpoint},
};
use bullet_trainer::{
    model::{
        DenseInput, InitSettings, ModelDefinition, ModelEvaluator, ModelInputs, ModelInputsMapper, ModelWeights,
        SavedFormat, SparseInput,
    },
    optimiser::{
        adam::{AdamW, AdamWParams},
        Optimiser,
    },
    reader::{DataReader, ReadMapLoader},
    run::{train, DefaultDevice, HostPool, TrainingSchedule, TrainingSteps},
};
use citrus_nnue::{
    board::{flip_view, stm_bitboards},
    features::{Features, K32H3_INPUTS, K32H3_MAX, PP_MAX, THREAT_INPUTS, THREAT_MAX},
    stream::{read_sources, Filter, HfStream},
};

const L1: usize = 1024;
const L2: usize = 16;
const L3: usize = 32;
const OUTPUT_BUCKETS: usize = 8;
const TP_INPUTS: usize = THREAT_INPUTS + citrus_nnue::features::PP_INPUTS;
const TP_MAX: usize = THREAT_MAX + PP_MAX;

// Quantisation, as in bullet's examples/advanced.
const Q0: i16 = 255;
const Q1: i16 = 128;
const Q: i16 = 64;
const FT_SHIFT: usize = 8;
const FT_SHIFT_SCALE: f32 = Q0 as f32 / ((1 << FT_SHIFT) as f32);
const I8_RANGE: f32 = i8::MAX as f32 / (Q1 as f32);
const L1_RANGE: f32 = I8_RANGE * FT_SHIFT_SCALE * FT_SHIFT_SCALE;
const TP_RANGE: f32 = i8::MAX as f32 / (Q0 as f32);

type InputTy = (((((SparseInput, SparseInput), SparseInput), SparseInput), SparseInput), DenseInput<f32>);

#[derive(Clone)]
struct Reader(HfStream);

impl DataReader<ChessBoard> for Reader {
    fn read_chunks<F: FnMut(&[ChessBoard]) -> bool>(&self, _skip: usize, f: F) {
        self.0.run(f);
    }
}

struct Args(Vec<String>);
impl Args {
    fn get<T: std::str::FromStr>(&self, key: &str, default: T) -> T {
        match self.0.iter().position(|a| a == key) {
            Some(i) => self.0[i + 1].parse().unwrap_or_else(|_| panic!("bad value for {key}")),
            None => default,
        }
    }
    fn opt(&self, key: &str) -> Option<String> {
        self.0.iter().position(|a| a == key).map(|i| self.0[i + 1].clone())
    }
}

/// Layer-stack index: Stockfish's (pieces - 1) / 4, 2..32 pieces -> 0..7.
fn stack_bucket(pos: &ChessBoard) -> i32 {
    ((pos.occ().count_ones() - 1) / 4) as i32
}

/// Fills one perspective's sparse inputs; unused slots end with -1.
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
    ModelInputsMapper::build(inputs, move |pos, step, (((((stm_tp, ntm_tp), stm_k), ntm_k), bucket), target)| {
        let stm = stm_bitboards(pos);
        fill(&feats, &stm, stm_tp, stm_k);
        fill(&feats, &flip_view(stm), ntm_tp, ntm_k);
        bucket[0] = stack_bucket(pos);
        let result = f32::from(pos.result) / 2.0;
        let score = 1.0 / (1.0 + (f32::from(-pos.score) / scale).exp());
        let lambda = wdl.blend(step.batch(), step.superbatch(), step.final_superbatch());
        target[0] = lambda * result + (1.0 - lambda) * score;
    })
}

fn main() {
    let args = Args(std::env::args().collect());
    let name: String = args.get("--name", "citrus".to_string());
    let out: String = args.get("--out", "/tmp/UTORID/nnue_runs".to_string());
    let superbatches: usize = args.get("--superbatches", 20);
    let sb_positions: usize = args.get("--sb-positions", 100_000_000);
    let batch: usize = args.get("--batch", 65_536);
    let lr_start: f32 = args.get("--lr", 1e-3);
    let lr_end: f32 = args.get("--lr-end", 1e-5);
    let warmup: usize = args.get("--warmup", 1000);
    let wdl_start: f32 = args.get("--wdl", 0.2);
    let wdl_end: f32 = args.get("--wdl-end", 0.4);
    let scale: f32 = args.get("--scale", 400.0);
    let save_every: usize = args.get("--save-every", 5);
    let map_threads: u8 = args.get("--map-threads", 3);
    let seed: u64 = args.get("--seed", 1);
    // Resuming: --resume DIR (a checkpoint written by this program) and
    // --start-sb N (the superbatch after the one it was saved at).
    let resume = args.opt("--resume");
    let start_sb: usize = args.get("--start-sb", 1);
    // Every save also copies quantised.bin here as NAME-sbN.bin.
    let keep_dir = args.opt("--keep-dir");
    // --eval-fens FILE (with --resume CHECKPOINT): print the float network's
    // raw output for each FEN and exit - the reference for the engine.
    let eval_fens = args.opt("--eval-fens");
    // --save-quantised FILE (with --resume CHECKPOINT): write only the
    // quantised net from the checkpoint's optimiser weights and exit. For a
    // checkpoint whose raw.bin / quantised.bin were cut short (c1-sb400, Nov
    // 18: the disk quota filled during the save, and bullet only prints such
    // errors).
    let save_quant = args.opt("--save-quantised");

    let sources = match (args.opt("--file"), args.opt("--sources")) {
        (Some(f), _) => vec![f],
        (None, Some(s)) => read_sources(&s),
        (None, None) => read_sources("data/sources.txt"),
    };
    let stream = HfStream {
        sources,
        streams: args.get("--streams", 4),
        decoders: args.get("--decoders", 3),
        buffer_positions: args.get("--buffer", 1 << 25),
        filter: Filter { keep: args.get("--keep", 0.5), ..Filter::default() },
        // a different data order after a resume, not a replay of the start
        seed: seed ^ (start_sb as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        stats: Default::default(),
        break_every: 0,
    };
    println!(
        "citrus-nnue train: {name} | {} sources, {} streams | {superbatches} superbatches x {sb_positions} positions, batch {batch} | lr {lr_start} cosine to {lr_end}, warmup {warmup} batches | WDL {wdl_start} -> {wdl_end} | scale {scale}",
        stream.sources.len(),
        stream.streams
    );

    let feats = Arc::new(Features::new());
    let inputs = ModelInputs::default()
        .add_sparse("stm/tp", (TP_INPUTS, 1), TP_MAX)
        .add_sparse("ntm/tp", (TP_INPUTS, 1), TP_MAX)
        .add_sparse("stm/k", (K32H3_INPUTS, 1), K32H3_MAX)
        .add_sparse("ntm/k", (K32H3_INPUTS, 1), K32H3_MAX)
        .add_sparse("buckets", (OUTPUT_BUCKETS, 1), 1)
        .add_dense("targets", (1, 1));

    let defn = ModelDefinition::build(
        &inputs,
        |builder, (((((stm_tp, ntm_tp), stm_k), ntm_k), buckets), target)| {
            let l0_tp = builder.new_affine("l0/tp/", TP_INPUTS, L1);
            let l0f = builder.new_weights("l0/fac", (L1, 768), InitSettings::Zeroed);
            let k_init = InitSettings::Normal { mean: 0.0, stdev: (2f32 / 32.0).sqrt() };
            let mut l0_k = builder.new_weights("l0/k", (L1, K32H3_INPUTS), k_init);
            l0_k = l0_k + l0f.repeat(K32H3_INPUTS / 768);

            let l1 = builder.new_affine("l1/", L1, OUTPUT_BUCKETS * L2);
            let l2 = builder.new_affine("l2/", L2 * 2, OUTPUT_BUCKETS * L3);
            let l3 = builder.new_affine("l3/", L3, OUTPUT_BUCKETS);

            let ft = |tp, k, start, end| (l0_tp.slice(start, end).forward(tp) + l0_k.slice_rows(start, end).matmul(k)).crelu();
            let stm_hidden = ft(stm_tp, stm_k, 0, L1 / 2) * ft(stm_tp, stm_k, L1 / 2, L1);
            let ntm_hidden = ft(ntm_tp, ntm_k, 0, L1 / 2) * ft(ntm_tp, ntm_k, L1 / 2, L1);
            let l0_out = stm_hidden.concat(ntm_hidden);

            let l1_out = l1.forward(l0_out).select(buckets);
            let hl2 = l1_out.concat(l1_out.abs_pow(2.0)).crelu();
            let l2_out = l2.forward(hl2).select(buckets);
            let l3_out = l3.forward(l2_out.crelu()).select(buckets);

            let loss = l3_out.sigmoid().squared_error(target);
            (Some(loss.reduce_sum_batch()), vec![("output".to_string(), l3_out)])
        },
    );

    let weights = ModelWeights::new(&defn, seed);
    let device = DefaultDevice::new(0).unwrap();
    let mut evaluator = ModelEvaluator::new(&defn, device.clone()).unwrap();
    let mut optimiser = Optimiser::<_, AdamW<_>>::new(defn, weights, device.clone(), AdamWParams::default()).unwrap();
    let ft_clip = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
    optimiser.set_params_for_weight("l0/fac", ft_clip);
    optimiser.set_params_for_weight("l0/k", ft_clip);
    let tp_clip = AdamWParams { max_weight: TP_RANGE, min_weight: -TP_RANGE, ..Default::default() };
    optimiser.set_params_for_weight("l0/tp/w", tp_clip);
    let l1_clip = AdamWParams { max_weight: L1_RANGE, min_weight: -L1_RANGE, ..Default::default() };
    optimiser.set_params_for_weight("l1/w", l1_clip);
    if let Some(dir) = &resume {
        optimiser.load_from_checkpoint(&format!("{dir}/optimiser_state")).unwrap();
        println!("resumed from {dir}, starting at superbatch {start_sb}");
    }

    let saved_format = vec![
        SavedFormat::id("l0/k")
            .transform(|weights, values| {
                let fac = weights.get("l0/fac").values.f32().repeat(K32H3_INPUTS / 768);
                assert_eq!(values.len(), fac.len());
                values.iter().zip(fac).map(|(&a, b)| a + b).collect()
            })
            .round()
            .quantise::<i16>(Q0),
        SavedFormat::id("l0/tp/w").round().quantise::<i8>(Q0),
        SavedFormat::id("l0/tp/b").round().quantise::<i16>(Q0),
        SavedFormat::id("l1/w")
            .transform(|_, values| values.iter().map(|f| f / (FT_SHIFT_SCALE * FT_SHIFT_SCALE)).collect())
            .round()
            .quantise::<i8>(Q1),
        SavedFormat::id("l1/b").round().quantise::<i32>(i32::from(Q) * 256),
        SavedFormat::id("l2/w").round().quantise::<i32>(i32::from(Q)),
        SavedFormat::id("l2/b").round().quantise::<i32>(i32::from(Q).pow(3)),
        SavedFormat::id("l3/w").round().quantise::<i32>(i32::from(Q)),
        SavedFormat::id("l3/b").round().quantise::<i32>(i32::from(Q).pow(4)),
    ];

    if let Some(path) = &save_quant {
        assert!(resume.is_some(), "--save-quantised needs --resume CHECKPOINT");
        save_quantised(&optimiser, &saved_format, path).unwrap();
        println!("wrote {path} ({} bytes)", std::fs::metadata(path).unwrap().len());
        return;
    }

    if let Some(path) = &eval_fens {
        evaluator.load_device_weights(optimiser.weights()).unwrap();
        let eval_mapper = make_mapper(&inputs, feats.clone(), scale, wdl::ConstantWDL { value: 0.0 });
        let pool = HostPool::new(device.clone());
        for fen in std::fs::read_to_string(path).unwrap().lines().filter(|l| !l.trim().is_empty()) {
            let fen = fen.split('|').next().unwrap().trim();
            let pos: ChessBoard = format!("{fen} | 0 | 0.5").parse().unwrap();
            let inputs = eval_mapper.map(&pool, &[pos], Default::default(), 1).unwrap().to_device(&device).unwrap();
            let output = evaluator.evaluate(&inputs).unwrap().get("output").unwrap();
            let [value] = output.to_host().unwrap().f32()[..] else { panic!() };
            println!("{value:.6}");
        }
        return;
    }

    std::fs::create_dir_all(&out).unwrap();
    let lr_schedule = lr::Warmup {
        inner: lr::CosineDecayLR { initial_lr: lr_start, final_lr: lr_end, final_superbatch: superbatches },
        warmup_batches: warmup,
    };
    let start = std::time::Instant::now();
    let report_stream = stream.clone();
    let mut previous: Option<String> = resume.clone();
    train(
        &mut optimiser,
        TrainingSchedule {
            steps: TrainingSteps {
                batch_size: batch,
                batches_per_superbatch: (sb_positions / batch).max(1),
                start_superbatch: start_sb,
                end_superbatch: superbatches,
            },
            lr_schedule: lr_schedule.boxed(),
            log_rate: 64,
            track_grad_norms: false,
        },
        ReadMapLoader::new(
            Reader(stream),
            make_mapper(&inputs, feats.clone(), scale, wdl::LinearWDL { start: wdl_start, end: wdl_end }),
            map_threads,
        ),
        |_, _, _| {},
        |optimiser, step| {
            let sb = step.superbatch();
            if sb.is_multiple_of(save_every) || sb == step.final_superbatch() {
                let path = format!("{out}/{name}-sb{sb}");
                save_to_checkpoint(optimiser, &saved_format, &path);
                println!("saved {path}");
                if let Some(keep) = &keep_dir {
                    std::fs::create_dir_all(keep).unwrap();
                    let net = format!("{keep}/{name}-sb{sb}.bin");
                    std::fs::copy(format!("{path}/quantised.bin"), &net).unwrap();
                    println!("kept {net}");
                }
                // Only the latest full checkpoint (~2 GB) is kept.
                if let Some(old) = previous.replace(path.clone()) {
                    if old != path {
                        let _ = std::fs::remove_dir_all(&old);
                    }
                }
                report_stream.report(start.elapsed().as_secs_f64());
            }
        },
    )
    .unwrap();

    // Sanity check: the trained net's evals (in units of `scale`) on a few positions.
    evaluator.load_device_weights(optimiser.weights()).unwrap();
    let eval_mapper = make_mapper(&inputs, feats.clone(), scale, wdl::ConstantWDL { value: 0.0 });
    let pool = HostPool::new(device.clone());
    for fen in [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1",
        "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
    ] {
        let pos: ChessBoard = format!("{fen} | 0 | 0.5").parse().unwrap();
        let inputs = eval_mapper.map(&pool, &[pos], Default::default(), 1).unwrap().to_device(&device).unwrap();
        let output = evaluator.evaluate(&inputs).unwrap().get("output").unwrap();
        let [value] = output.to_host().unwrap().f32()[..] else { panic!() };
        println!("eval {:>7.0}  {fen}", scale * value);
    }
}
