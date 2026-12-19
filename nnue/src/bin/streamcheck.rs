//! streamcheck: tests the HuggingFace stream without a GPU.
//!
//!   streamcheck --file URL_OR_PATH --positions N [--break-every K] [--keep 1.0]
//!       one stream, one decoder: the order is deterministic, so the printed
//!       hash of the first N positions must be the same with and without
//!       --break-every (which drops the connection every K chunks).
//!   streamcheck --sources data/sources.txt --seconds S [--streams 4] [--decoders 3]
//!       throughput: MB/s, positions/s read and kept, bytes per position.
use citrus_nnue::stream::{read_sources, Filter, HfStream};
use std::time::Instant;

fn get<T: std::str::FromStr>(a: &[String], k: &str, d: T) -> T {
    a.iter().position(|x| x == k).map(|i| a[i + 1].parse().ok().unwrap()).unwrap_or(d)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let file: Option<String> = a.iter().position(|x| x == "--file").map(|i| a[i + 1].clone());
    let sources = match &file {
        Some(f) => vec![f.clone()],
        None => read_sources(&get(&a, "--sources", "data/sources.txt".to_string())),
    };
    let positions: u64 = get(&a, "--positions", u64::MAX);
    let seconds: f64 = get(&a, "--seconds", f64::MAX);
    let deterministic = file.is_some();
    let stream = HfStream {
        sources,
        streams: if deterministic { 1 } else { get(&a, "--streams", 4) },
        decoders: if deterministic { 1 } else { get(&a, "--decoders", 3) },
        buffer_positions: get(&a, "--buffer", 1 << 20),
        filter: Filter { keep: get(&a, "--keep", if deterministic { 1.0 } else { 0.5 }), ..Filter::default() },
        seed: 1,
        stats: Default::default(),
        break_every: get(&a, "--break-every", 0),
    };
    let start = Instant::now();
    let (mut seen, mut hash) = (0u64, 0xcbf2_9ce4_8422_2325u64);
    stream.run(|buf| {
        for b in buf {
            if seen == positions {
                break;
            }
            // FNV-1a over the position's 32 bytes, in order
            let bytes: [u8; 32] = unsafe { std::mem::transmute(*b) };
            for x in bytes {
                hash = (hash ^ x as u64).wrapping_mul(0x100_0000_01b3);
            }
            seen += 1;
        }
        seen >= positions || start.elapsed().as_secs_f64() > seconds
    });
    stream.report(start.elapsed().as_secs_f64());
    println!("positions {seen} hash {hash:016x}");
}
