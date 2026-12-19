//! Training positions streamed straight from HuggingFace, never touching disk.
//!
//! The cluster's GPU nodes have 29 GB of local disk and the home quota is
//! nearly full, while the relabelled binpacks are 5-70 GB each. So the
//! trainer reads them over HTTP: a binpack is a sequence of independent
//! chunks, each `BINP` + a little-endian u32 length + the chunk, so a reader
//! that knows its byte offset can resume a dropped connection with a Range
//! request at the next chunk boundary and lose nothing.
//!
//! Pipeline (all threads stop when the consumer asks to):
//!
//!   S download streams   each walks its share of the sources, chunk by chunk
//!         |  raw chunks
//!   D decoder threads     decode, filter, convert to bulletformat ChessBoard
//!         |  boards
//!   consumer              fills a shuffle buffer, shuffles, hands it on
//!
//! Positions inside a binpack come game by game, so neighbours are strongly
//! correlated. Three things spread them: several files are read at once (one
//! per stream), `keep` drops a random share of positions, and the shuffle
//! buffer mixes many millions before training sees them.
//!
//! A source is an https URL or a local path (for tests).

use crate::board::entry_to_chessboard;
use bulletformat::ChessBoard;
use sfbinpack::chess::{piece::Piece, r#move::MoveType};
use sfbinpack::{ChunkReader, TrainingDataEntry};
use std::fs::File;
use std::io::{BufReader, ErrorKind, Read};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Which positions to train on. The defaults are the usual ones for
/// Stockfish binpacks: no positions in check, none whose best move is a
/// capture or promotion (the eval of a position about to change material is
/// the search's job, not the net's), no mate or unknown scores, and skip
/// the first plies of each game, which every game shares.
#[derive(Clone, Debug)]
pub struct Filter {
    pub min_ply: u16,
    pub max_abs_score: i16,
    pub skip_noisy: bool,
    pub skip_in_check: bool,
    /// Probability of keeping a position that passed the rules above.
    pub keep: f64,
}

impl Default for Filter {
    fn default() -> Self {
        Self { min_ply: 16, max_abs_score: 10_000, skip_noisy: true, skip_in_check: true, keep: 0.5 }
    }
}

impl Filter {
    pub fn accepts(&self, e: &TrainingDataEntry) -> bool {
        if e.ply < self.min_ply || e.score.unsigned_abs() >= self.max_abs_score as u16 {
            return false;
        }
        if self.skip_noisy
            && (e.mv.mtype() == MoveType::Promotion
                || e.mv.mtype() == MoveType::EnPassant
                || (e.mv.mtype() == MoveType::Normal && e.pos.piece_at(e.mv.to()) != Piece::none()))
        {
            return false;
        }
        if self.skip_in_check && e.pos.is_checked(e.pos.side_to_move()) {
            return false;
        }
        true
    }
}

#[derive(Default)]
pub struct Stats {
    pub bytes: AtomicU64,
    pub chunks: AtomicU64,
    pub read: AtomicU64,
    pub kept: AtomicU64,
    pub retries: AtomicU64,
    pub files_done: AtomicU64,
}

#[derive(Clone)]
pub struct HfStream {
    pub sources: Vec<String>,
    pub streams: usize,
    pub decoders: usize,
    pub buffer_positions: usize,
    pub filter: Filter,
    pub seed: u64,
    pub stats: Arc<Stats>,
    /// Testing only: drop the connection after this many chunks (0 = never),
    /// to check that resuming loses and repeats nothing.
    pub break_every: u64,
}

/// xorshift64*: small, fast, good enough for skipping and shuffling.
#[derive(Clone)]
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Reads up to `buf.len()` bytes; Ok(n) with n < len only at end of stream.
fn read_full(r: &mut impl Read, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut n = 0;
    while n < buf.len() {
        match r.read(&mut buf[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(n)
}

enum Opened {
    Stream(Box<dyn Read + Send>),
    /// The server has nothing past this offset: the file is finished.
    End,
}

fn open(agent: &ureq::Agent, source: &str, offset: u64) -> std::io::Result<Opened> {
    if !source.starts_with("http") {
        let mut f = BufReader::with_capacity(1 << 20, File::open(source)?);
        std::io::copy(&mut (&mut f).take(offset), &mut std::io::sink())?;
        return Ok(Opened::Stream(Box::new(f)));
    }
    let resp = agent.get(source).set("Range", &format!("bytes={offset}-")).call();
    match resp {
        Ok(r) => {
            let partial = r.status() == 206;
            let mut rd: Box<dyn Read + Send> = Box::new(BufReader::with_capacity(1 << 20, r.into_reader()));
            if !partial && offset > 0 {
                // Server ignored the Range header: skip what we already have.
                std::io::copy(&mut (&mut rd).take(offset), &mut std::io::sink())?;
            }
            Ok(Opened::Stream(rd))
        }
        Err(ureq::Error::Status(416, _)) => Ok(Opened::End),
        Err(e) => Err(std::io::Error::new(ErrorKind::Other, e.to_string())),
    }
}

/// Streams one source chunk by chunk into `tx`, reconnecting on errors.
/// Returns false if the consumer has gone (stop everything).
fn stream_source(
    agent: &ureq::Agent,
    source: &str,
    tx: &std::sync::mpsc::SyncSender<Vec<u8>>,
    stop: &AtomicBool,
    stats: &Stats,
    break_every: u64,
) -> bool {
    let mut offset = 0u64;
    let mut failures = 0u32;
    loop {
        if stop.load(Ordering::Relaxed) {
            return false;
        }
        let mut rd = match open(agent, source, offset) {
            Ok(Opened::Stream(rd)) => rd,
            Ok(Opened::End) => return true,
            Err(e) => {
                failures += 1;
                stats.retries.fetch_add(1, Ordering::Relaxed);
                if failures > 30 {
                    eprintln!("[stream] giving up on {source} at byte {offset}: {e}");
                    return true;
                }
                std::thread::sleep(Duration::from_secs((1u64 << failures.min(6)).min(60)));
                continue;
            }
        };
        // Read chunks until the stream ends or breaks.
        let mut this_connection = 0u64;
        loop {
            if break_every > 0 && this_connection == break_every {
                break; // simulated failure
            }
            this_connection += 1;
            let mut header = [0u8; 8];
            match read_full(&mut rd, &mut header) {
                Ok(0) => return true, // clean end of file
                Ok(8) => {}
                Ok(_) | Err(_) => break, // broken mid-header: reconnect at `offset`
            }
            if &header[0..4] != b"BINP" {
                eprintln!("[stream] bad chunk magic in {source} at byte {offset}; skipping the rest of it");
                return true;
            }
            let size = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
            let mut chunk = vec![0u8; size];
            match read_full(&mut rd, &mut chunk) {
                Ok(n) if n == size => {}
                _ => break, // broken mid-chunk: reconnect at `offset`
            }
            offset += 8 + size as u64;
            failures = 0;
            stats.bytes.fetch_add(8 + size as u64, Ordering::Relaxed);
            stats.chunks.fetch_add(1, Ordering::Relaxed);
            if tx.send(chunk).is_err() {
                return false;
            }
        }
        failures += 1;
        stats.retries.fetch_add(1, Ordering::Relaxed);
        if break_every == 0 {
            std::thread::sleep(Duration::from_secs((1u64 << failures.min(6)).min(60)));
        } else {
            failures = 0;
        }
    }
}

impl HfStream {
    /// Calls `f` with shuffled buffers of positions until it returns true.
    pub fn run(&self, f: impl FnMut(&[ChessBoard]) -> bool) {
        self.run_with(entry_to_chessboard, f)
    }

    /// The same with each kept position converted by `conv` (e.g. into
    /// Citrus's 72-byte records instead of bullet's ChessBoard).
    pub fn run_with<T: Copy + Send + 'static>(
        &self,
        conv: fn(&TrainingDataEntry) -> T,
        mut f: impl FnMut(&[T]) -> bool,
    ) {
        let stop = Arc::new(AtomicBool::new(false));
        let (chunk_tx, chunk_rx) = sync_channel::<Vec<u8>>(64);
        let chunk_rx = Arc::new(Mutex::new(chunk_rx));
        let (board_tx, board_rx) = sync_channel::<Vec<T>>(4 * self.decoders);

        // Download streams: stream i takes sources i, i+S, i+2S, ... and walks
        // them in a fresh random order each pass, forever.
        for s in 0..self.streams {
            let mine: Vec<String> = self.sources.iter().skip(s).step_by(self.streams).cloned().collect();
            if mine.is_empty() {
                continue;
            }
            let (tx, stop, stats, brk) = (chunk_tx.clone(), stop.clone(), self.stats.clone(), self.break_every);
            let mut rng = Rng::new(self.seed ^ (s as u64 + 1) * 0x5851_F42D_4C95_7F2D);
            std::thread::spawn(move || {
                let agent = ureq::AgentBuilder::new()
                    .timeout_connect(Duration::from_secs(30))
                    .timeout_read(Duration::from_secs(120))
                    .build();
                loop {
                    let mut order = mine.clone();
                    for i in (1..order.len()).rev() {
                        order.swap(i, rng.below(i + 1));
                    }
                    for source in &order {
                        if !stream_source(&agent, source, &tx, &stop, &stats, brk) {
                            return;
                        }
                        stats.files_done.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        }
        drop(chunk_tx);

        for d in 0..self.decoders {
            let (rx, tx, filter, stats) = (chunk_rx.clone(), board_tx.clone(), self.filter.clone(), self.stats.clone());
            let mut rng = Rng::new(self.seed ^ 0xD1B5_4A32_D192_ED03 ^ d as u64);
            std::thread::spawn(move || loop {
                let chunk = match rx.lock().unwrap().recv() {
                    Ok(c) => c,
                    Err(_) => return,
                };
                let mut boards = Vec::with_capacity(chunk.len() / 2);
                let mut reader = ChunkReader::default();
                let mut read = 0;
                while reader.has_next(&chunk) {
                    let e = reader.next(&chunk);
                    read += 1;
                    if filter.accepts(&e) && rng.unit() < filter.keep {
                        boards.push(conv(&e));
                    }
                }
                stats.read.fetch_add(read, Ordering::Relaxed);
                stats.kept.fetch_add(boards.len() as u64, Ordering::Relaxed);
                if tx.send(boards).is_err() {
                    return;
                }
            });
        }
        drop(board_tx);

        self.consume(board_rx, &stop, &mut f);
        stop.store(true, Ordering::Relaxed);
    }

    fn consume<T: Copy>(&self, rx: Receiver<Vec<T>>, stop: &AtomicBool, f: &mut impl FnMut(&[T]) -> bool) {
        let mut rng = Rng::new(self.seed ^ 0xA076_1D64_78BD_642F);
        let mut buffer: Vec<T> = Vec::with_capacity(self.buffer_positions);
        let (mut last_report, start) = (Instant::now(), Instant::now());
        while let Ok(boards) = rx.recv() {
            buffer.extend_from_slice(&boards);
            if last_report.elapsed() > Duration::from_secs(300) {
                self.report(start.elapsed().as_secs_f64());
                last_report = Instant::now();
            }
            if buffer.len() >= self.buffer_positions {
                for i in (1..buffer.len()).rev() {
                    buffer.swap(i, rng.below(i + 1));
                }
                if f(&buffer) {
                    stop.store(true, Ordering::Relaxed);
                    return;
                }
                buffer.clear();
            }
        }
        // Every source failed for good: hand on what is left, then stop.
        if !buffer.is_empty() {
            f(&buffer);
        }
    }

    pub fn report(&self, secs: f64) {
        let s = &self.stats;
        let (bytes, read, kept) =
            (s.bytes.load(Ordering::Relaxed), s.read.load(Ordering::Relaxed), s.kept.load(Ordering::Relaxed));
        eprintln!(
            "[stream] {:.1} GB in {:.0} s ({:.1} MB/s), {} chunks, positions read {} kept {} ({:.1}%, {:.0}/s), {:.2} bytes/position, retries {}, files done {}",
            bytes as f64 / 1e9,
            secs,
            bytes as f64 / 1e6 / secs.max(1e-9),
            s.chunks.load(Ordering::Relaxed),
            read,
            kept,
            100.0 * kept as f64 / read.max(1) as f64,
            kept as f64 / secs.max(1e-9),
            bytes as f64 / read.max(1) as f64,
            s.retries.load(Ordering::Relaxed),
            s.files_done.load(Ordering::Relaxed),
        );
    }
}

/// Sources from a file: one URL or path per line, `#` comments allowed.
pub fn read_sources(path: &str) -> Vec<String> {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{path}: {e}"))
        .lines()
        .map(|l| l.split('#').next().unwrap().trim().to_string())
        .filter(|l| !l.is_empty())
        .collect()
}
