//! Converting Stockfish binpack entries to bullet's `ChessBoard`, and reading
//! that board back as bitboards.
//!
//! `entry_to_chessboard` follows bullet's own conversion
//! (bullet_lib/src/value/loader/sfbinpack.rs, MIT, Jamie Whiting), so the
//! feature checker exercises the same path the trainer will.

use bulletformat::ChessBoard;
use sfbinpack::chess::{color::Color, piecetype::PieceType};
use sfbinpack::TrainingDataEntry;

/// Bitboard slots, as montyformat numbers them.
pub const WHITE: usize = 0;
pub const BLACK: usize = 1;
pub const PAWN: usize = 2;
pub const KNIGHT: usize = 3;
pub const BISHOP: usize = 4;
pub const ROOK: usize = 5;
pub const QUEEN: usize = 6;
pub const KING: usize = 7;

pub fn entry_to_chessboard(entry: &TrainingDataEntry) -> ChessBoard {
    let mut bbs = [0u64; 8];
    let stm = usize::from(entry.pos.side_to_move().ordinal());
    let pc_bb = |pt| {
        entry.pos.pieces_bb_color(Color::Black, pt).bits() | entry.pos.pieces_bb_color(Color::White, pt).bits()
    };
    bbs[0] = entry.pos.pieces_bb(Color::White).bits();
    bbs[1] = entry.pos.pieces_bb(Color::Black).bits();
    bbs[2] = pc_bb(PieceType::Pawn);
    bbs[3] = pc_bb(PieceType::Knight);
    bbs[4] = pc_bb(PieceType::Bishop);
    bbs[5] = pc_bb(PieceType::Rook);
    bbs[6] = pc_bb(PieceType::Queen);
    bbs[7] = pc_bb(PieceType::King);

    let mut score = entry.score;
    let mut result = f32::from(1 + entry.result) / 2.0;
    if stm > 0 {
        score = -score;
        result = 1.0 - result;
    }
    ChessBoard::from_raw(bbs, stm, score, result).expect("malformed binpack entry")
}

/// The board from the side to move's point of view: slot WHITE holds the side
/// to move's pieces (bulletformat stores positions side-to-move relative,
/// flipped vertically when Black is to move).
pub fn stm_bitboards(pos: &ChessBoard) -> [u64; 8] {
    let mut bbs = [0u64; 8];
    for (pc, sq) in pos.into_iter() {
        let bit = 1u64 << sq;
        bbs[usize::from(pc & 8 > 0)] |= bit;
        bbs[2 + usize::from(pc & 7)] |= bit;
    }
    bbs
}

/// The same board from the other side: colours swapped, flipped vertically.
pub fn flip_view(mut bbs: [u64; 8]) -> [u64; 8] {
    bbs.swap(WHITE, BLACK);
    for bb in bbs.iter_mut() {
        *bb = bb.swap_bytes();
    }
    bbs
}
