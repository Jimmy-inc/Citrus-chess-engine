//! stream_records [--sources FILE] [--exclude SUBSTR] [--keep P] [--buffer N]
//!                [--seed S] [--streams N] [--decoders N]
//!
//! The HuggingFace binpack stream (stream.rs) as Citrus training records on
//! stdout: train_v2.py's 72-byte EVAL_RECORD (pieces 1-12, side to move 1 =
//! White, castling bits 1/2/4/8, en passant square or -1, the move played,
//! and the score as int16 from the side to move's view). Runs until the
//! reader closes the pipe. For training Citrus's value head on BT4's evals
//! (train_value_head.py), so unlike the NNUE stream it keeps captures,
//! checks and every ply: the search asks the value head about all of them.
//! The score stays in the binpack's own units; the trainer calibrates it.
use citrus_nnue::stream::{read_sources, Filter, HfStream};
use sfbinpack::chess::castling_rights::CastlingRights;
use sfbinpack::chess::color::Color;
use sfbinpack::chess::coords::Square;
use sfbinpack::chess::piece::Piece;
use sfbinpack::TrainingDataEntry;
use std::io::Write;

#[derive(Clone, Copy)]
#[repr(C, packed)]
struct Record {
    pieces: [i8; 64],
    stm: i8,
    castling: i8,
    ep: i8,
    from_sq: i8,
    to_sq: i8,
    promo: i8,
    cp: i16,
}
const _SIZE: () = assert!(std::mem::size_of::<Record>() == 72);

fn to_record(e: &TrainingDataEntry) -> Record {
    let mut pieces = [0i8; 64];
    for sq in 0..64u32 {
        let p = e.pos.piece_at(Square::new(sq));
        if p != Piece::none() {
            let (pt, col) = p.parts();
            pieces[sq as usize] = (pt.ordinal() as i8 + 1) + if col == Color::Black { 6 } else { 0 };
        }
    }
    let cr = e.pos.castling_rights();
    let mut castling = 0i8;
    for (bit, right) in [
        (1, CastlingRights::WHITE_KING_SIDE),
        (2, CastlingRights::WHITE_QUEEN_SIDE),
        (4, CastlingRights::BLACK_KING_SIDE),
        (8, CastlingRights::BLACK_QUEEN_SIDE),
    ] {
        if cr.contains(right) {
            castling |= bit;
        }
    }
    let ep = e.pos.ep_square();
    let promo = e.mv.promoted_piece();
    Record {
        pieces,
        stm: if e.pos.side_to_move() == Color::White { 1 } else { 0 },
        castling,
        ep: if ep == Square::NONE { -1 } else { ep.index() as i8 },
        from_sq: e.mv.from().index() as i8,
        to_sq: e.mv.to().index() as i8,
        // python-chess numbering: knight 2 .. queen 5, 0 = none
        promo: if promo == Piece::none() { 0 } else { promo.parts().0.ordinal() as i8 + 1 },
        cp: e.score.clamp(-32000, 32000),
    }
}

fn get<T: std::str::FromStr>(a: &[String], k: &str, d: T) -> T {
    a.iter().position(|x| x == k).map(|i| a[i + 1].parse().ok().expect(k)).unwrap_or(d)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let exclude: Option<String> = a.iter().position(|x| x == "--exclude").map(|i| a[i + 1].clone());
    let sources: Vec<String> = read_sources(&get(&a, "--sources", "data/sources.txt".to_string()))
        .into_iter()
        .filter(|s| exclude.as_ref().map_or(true, |x| !s.contains(x.as_str())))
        .collect();
    let stream = HfStream {
        sources,
        streams: get(&a, "--streams", 3),
        decoders: get(&a, "--decoders", 2),
        buffer_positions: get(&a, "--buffer", 4_000_000),
        // only positions without a score (Stockfish's VALUE_NONE, 32002) are dropped
        filter: Filter { min_ply: 0, max_abs_score: 32001, skip_noisy: false, skip_in_check: false, keep: get(&a, "--keep", 0.5) },
        seed: get(&a, "--seed", 1),
        stats: Default::default(),
        break_every: 0,
    };
    let mut out = std::io::BufWriter::with_capacity(1 << 22, std::io::stdout().lock());
    stream.run_with(to_record, |buf| {
        let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, buf.len() * 72) };
        out.write_all(bytes).is_err() || out.flush().is_err()
    });
}
