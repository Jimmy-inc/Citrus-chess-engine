//! featdump BINPACK [MAX]: every position's input features, both
//! perspectives, sorted, one line per block:
//!     <position> <s|n> <K|T|P> idx idx ...
//! s = side to move, n = the other side. The same format as
//! ref/npt_featdump.cpp prints from nnue-pytorch's data loader, so the two
//! outputs must be byte-identical.
//!
//!   featdump --fens BINPACK N [STRIDE]   every STRIDE-th position (default
//!                                        50) as a FEN, N of them
//!   featdump --val BINPACK N [STRIDE]    a validation set: N positions that
//!                                        pass the training filter, every
//!                                        STRIDE-th, as "fen | score | result"
//!                                        (white-relative, bullet's text form)
//!   featdump --fen-file FILE             the features of each FEN in FILE,
//!                                        in the format above (to compare
//!                                        with the engine's `citrus_ab cfeat`)
use citrus_nnue::board::{entry_to_chessboard, flip_view, stm_bitboards};
use citrus_nnue::features::Features;
use sfbinpack::{read_chunk_into, ChunkReader};
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};

fn line(out: &mut impl Write, n: usize, persp: char, block: char, mut v: Vec<usize>) {
    v.sort_unstable();
    write!(out, "{n} {persp} {block}").unwrap();
    for i in v {
        write!(out, " {i}").unwrap();
    }
    writeln!(out).unwrap();
}

fn dump(out: &mut impl Write, feats: &Features, n: usize, board: &bulletformat::ChessBoard) {
    let stm = stm_bitboards(board);
    for (persp, bbs) in [('s', stm), ('n', flip_view(stm))] {
        let mut k = Vec::new();
        feats.k32h3(&bbs, |i| k.push(i));
        line(out, n, persp, 'K', k);
        let mut t = Vec::new();
        feats.threats(&bbs, |i| t.push(i));
        line(out, n, persp, 'T', t);
        let mut p = Vec::new();
        feats.pawn_pairs(&bbs, |i| p.push(i));
        line(out, n, persp, 'P', p);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("--fen-file") {
        let feats = Features::new();
        let mut out = BufWriter::new(std::io::stdout().lock());
        let text = std::fs::read_to_string(&args[2]).unwrap();
        for (n, fen) in text.lines().filter(|l| !l.trim().is_empty()).enumerate() {
            let fen = fen.split('|').next().unwrap().trim();
            let board: bulletformat::ChessBoard = format!("{fen} | 0 | 0.5").parse().unwrap();
            dump(&mut out, &feats, n, &board);
        }
        out.flush().unwrap();
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("--val") {
        let want: usize = args[3].parse().unwrap();
        let stride: usize = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(10);
        let filter = citrus_nnue::stream::Filter::default();
        let mut reader = BufReader::new(File::open(&args[2]).unwrap());
        let mut out = BufWriter::new(std::io::stdout().lock());
        let (mut chunk, mut seen, mut written) = (Vec::new(), 0usize, 0usize);
        'v: while read_chunk_into(&mut reader, &mut chunk).unwrap_or(false) {
            let mut cr = ChunkReader::default();
            while cr.has_next(&chunk) {
                let e = cr.next(&chunk);
                if !filter.accepts(&e) {
                    continue;
                }
                seen += 1;
                if seen % stride != 0 {
                    continue;
                }
                let white = e.pos.side_to_move() == sfbinpack::chess::color::Color::White;
                let score = if white { i32::from(e.score) } else { -i32::from(e.score) };
                let r = if white { e.result } else { -e.result };
                let result = match r { 1 => "1.0", 0 => "0.5", _ => "0.0" };
                writeln!(out, "{} | {score} | {result}", e.pos.fen().unwrap()).unwrap();
                written += 1;
                if written == want {
                    break 'v;
                }
            }
        }
        out.flush().unwrap();
        eprintln!("{written} validation positions");
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("--fens") {
        let want: usize = args[3].parse().unwrap();
        let stride: usize = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(50);
        let mut reader = BufReader::new(File::open(&args[2]).unwrap());
        let mut out = BufWriter::new(std::io::stdout().lock());
        let (mut chunk, mut seen, mut written) = (Vec::new(), 0usize, 0usize);
        'all: while read_chunk_into(&mut reader, &mut chunk).unwrap_or(false) {
            let mut cr = ChunkReader::default();
            while cr.has_next(&chunk) {
                let e = cr.next(&chunk);
                seen += 1;
                if seen % stride == 0 {
                    writeln!(out, "{}", e.pos.fen().unwrap()).unwrap();
                    written += 1;
                    if written == want {
                        break 'all;
                    }
                }
            }
        }
        out.flush().unwrap();
        return;
    }
    let path = args.get(1).expect("usage: featdump BINPACK [MAX]");
    let max: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(usize::MAX);
    let feats = Features::new();
    let mut reader = BufReader::new(File::open(path).unwrap());
    let mut out = BufWriter::new(std::io::stdout().lock());
    let mut chunk = Vec::new();
    let mut n = 0;
    'outer: while read_chunk_into(&mut reader, &mut chunk).unwrap_or(false) {
        let mut cr = ChunkReader::default();
        while cr.has_next(&chunk) {
            if n == max {
                break 'outer;
            }
            let entry = cr.next(&chunk);
            dump(&mut out, &feats, n, &entry_to_chessboard(&entry));
            n += 1;
        }
    }
    out.flush().unwrap();
    eprintln!("{n} positions");
}
