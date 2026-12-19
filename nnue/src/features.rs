//! The network's input features, in Stockfish's index layout so that
//! nnue-pytorch's data loader can check them index for index
//! (`featdump` here against `ref/npt_featdump.cpp` there).
//!
//! Three blocks, each computed for one perspective ("us"). Every function
//! here takes bitboards in which slot WHITE holds *our* pieces and the board
//! is oriented with us playing up the board: for the side to move that is
//! `board::stm_bitboards`, for the other side `board::flip_view` of it.
//! Stockfish computes Black's perspective by flipping squares vertically and
//! swapping colours, which is exactly what `flip_view` does, so one
//! white-perspective implementation serves both.
//!
//!   K32H3        73,728  piece-square relative to our king: the board is
//!                        mirrored so our king stands on files e-h (32 king
//!                        squares), times 3 material states (opponent has a
//!                        queen / any rook or queen on the board / neither)
//!   Full_Threats 59,808  "piece A on square s attacks piece B on square t",
//!                        pawns to queens as attackers, kings never targets,
//!                        pawn-on-pawn left to PP_3Wide, same-type pairs once
//!   PP_3Wide      4,560  pairs of pawns on the same or adjacent files
//!
//! Plus 768 virtual factoriser inputs for K32H3 (the same piece-square in
//! every bucket), which exist only in training.

use crate::board::{BISHOP, BLACK, KING, KNIGHT, PAWN, QUEEN, ROOK, WHITE};
use montyformat::chess::Attacks;

pub const K32H3_INPUTS: usize = 768 * 96;
pub const K32H3_MAX: usize = 32;
pub const THREAT_INPUTS: usize = 59_808;
pub const THREAT_MAX: usize = 128;
pub const PP_INPUTS: usize = 96 * 95 / 2;
pub const PP_MAX: usize = 100;

// Piece types as Stockfish numbers them: P N B R Q K = 0..5.
const PT_PAWN: usize = 0;

/// Valid (attacker, target) type pairs and their slot; -1 = not a feature.
/// Pawns attack only knights and rooks here (bishops and queens are left
/// out by Stockfish's design), kings attack nothing and are never targets.
const MAP: [[i32; 6]; 6] = [
    [-1, 0, -1, 1, -1, -1],
    [0, 1, 2, 3, 4, -1],
    [0, 1, 2, 3, -1, -1],
    [0, 1, 2, 3, -1, -1],
    [0, 1, 2, 3, 4, -1],
    [-1, -1, -1, -1, -1, -1],
];
/// Target slots per attacker type, both colours together.
const NUM_VALID_TARGETS: [usize; 6] = [4, 10, 8, 8, 10, 0];

/// Oriented king square -> king bucket (files a-d never occur: mirrored).
#[rustfmt::skip]
const KING_BUCKETS: [i32; 64] = [
    -1, -1, -1, -1, 31, 30, 29, 28,
    -1, -1, -1, -1, 27, 26, 25, 24,
    -1, -1, -1, -1, 23, 22, 21, 20,
    -1, -1, -1, -1, 19, 18, 17, 16,
    -1, -1, -1, -1, 15, 14, 13, 12,
    -1, -1, -1, -1, 11, 10,  9,  8,
    -1, -1, -1, -1,  7,  6,  5,  4,
    -1, -1, -1, -1,  3,  2,  1,  0,
];

pub struct Features {
    /// [colour * 5 + type][0..64] = first index of `from`'s attacks,
    /// [..][64] = attacks per target slot, [..][65] = this attacker's offset.
    threat_off: [[usize; 66]; 10],
    /// Empty-board attacks of knight..queen (types 1..4).
    pseudo: [[u64; 64]; 5],
    pawn_attacks: [[u64; 64]; 2],
}

impl Default for Features {
    fn default() -> Self {
        Self::new()
    }
}

fn for_each_bit(mut bb: u64, mut f: impl FnMut(usize)) {
    while bb != 0 {
        f(bb.trailing_zeros() as usize);
        bb &= bb - 1;
    }
}

/// Our king's square, and the XOR that mirrors the board so it stands on
/// files e-h (Stockfish's OrientTBL for White: h1 = 7 if the king is on a-d).
fn orientation(bbs: &[u64; 8]) -> (usize, usize) {
    let ksq = (bbs[WHITE] & bbs[KING]).trailing_zeros() as usize;
    (ksq, if ksq % 8 < 4 { 7 } else { 0 })
}

/// 3-file band around `sq`, ranks 2-7, without `sq` itself.
fn pawn_pair_mask(sq: usize) -> u64 {
    const FILE_A: u64 = 0x0101_0101_0101_0101;
    const RANK_1: u64 = 0xFF;
    const RANK_8: u64 = 0xFF << 56;
    let f = sq & 7;
    let mut files = FILE_A << f;
    if f > 0 {
        files |= FILE_A << (f - 1);
    }
    if f < 7 {
        files |= FILE_A << (f + 1);
    }
    files & !RANK_1 & !RANK_8 & !(1u64 << sq)
}

impl Features {
    pub fn new() -> Self {
        let mut pseudo = [[0u64; 64]; 5];
        let mut pawn_attacks = [[0u64; 64]; 2];
        for sq in 0..64 {
            pseudo[1][sq] = Attacks::knight(sq);
            pseudo[2][sq] = Attacks::bishop(sq, 0);
            pseudo[3][sq] = Attacks::rook(sq, 0);
            pseudo[4][sq] = pseudo[2][sq] | pseudo[3][sq];
            pawn_attacks[0][sq] = Attacks::pawn(sq, 0);
            pawn_attacks[1][sq] = Attacks::pawn(sq, 1);
        }

        let mut threat_off = [[0usize; 66]; 10];
        let mut piece_offset = 0;
        for piece in 0..10 {
            let (colour, pt) = (piece / 5, piece % 5);
            threat_off[piece][65] = piece_offset;
            let mut square_offset = 0;
            for from in 0..64 {
                threat_off[piece][from] = square_offset;
                if pt == PT_PAWN {
                    if (8..56).contains(&from) {
                        square_offset += pawn_attacks[colour][from].count_ones() as usize;
                    }
                } else {
                    square_offset += pseudo[pt][from].count_ones() as usize;
                }
            }
            threat_off[piece][64] = square_offset;
            piece_offset += NUM_VALID_TARGETS[pt] * square_offset;
        }
        assert_eq!(piece_offset, THREAT_INPUTS, "threat feature count");

        Self { threat_off, pseudo, pawn_attacks }
    }

    /// One threat's index, or None if it is not a feature. Squares are raw;
    /// colours are already ours (WHITE) / theirs (BLACK).
    #[allow(clippy::too_many_arguments)]
    fn threat_index(
        &self,
        a_pt: usize,
        a_col: usize,
        from: usize,
        to: usize,
        d_pt: usize,
        d_col: usize,
        orient: usize,
    ) -> Option<usize> {
        let (from, to) = (from ^ orient, to ^ orient);
        let slot = MAP[a_pt][d_pt];
        if slot < 0 {
            return None;
        }
        let enemy = a_col != d_col;
        if a_pt == d_pt && (enemy || a_pt != PT_PAWN) && from < to {
            return None;
        }
        let attacks = if a_pt == PT_PAWN { self.pawn_attacks[a_col][from] } else { self.pseudo[a_pt][from] };
        let off = &self.threat_off[a_col * 5 + a_pt];
        Some(
            off[65]
                + (d_col * (NUM_VALID_TARGETS[a_pt] / 2) + slot as usize) * off[64]
                + off[from]
                + (attacks & ((1u64 << to) - 1)).count_ones() as usize,
        )
    }

    /// Full_Threats for the perspective in slot WHITE.
    pub fn threats(&self, bbs: &[u64; 8], mut f: impl FnMut(usize)) {
        let (_, orient) = orientation(bbs);
        let occ = bbs[WHITE] | bbs[BLACK];
        let targets = occ & !bbs[KING];
        let all_pawns = bbs[PAWN];

        let mut piece_at = [(usize::MAX, usize::MAX); 64];
        for col in [WHITE, BLACK] {
            for slot in PAWN..=KING {
                for_each_bit(bbs[col] & bbs[slot], |sq| piece_at[sq] = (slot - PAWN, col));
            }
        }

        for col in [WHITE, BLACK] {
            // Pawns: diagonal attacks on non-pawn, non-king pieces.
            for_each_bit(bbs[col] & bbs[PAWN], |from| {
                for_each_bit(self.pawn_attacks[col][from] & targets & !all_pawns, |to| {
                    let (d_pt, d_col) = piece_at[to];
                    if let Some(i) = self.threat_index(PT_PAWN, col, from, to, d_pt, d_col, orient) {
                        f(i);
                    }
                });
            });
            // Knights to queens: real attacks (sliders stop at the first piece),
            // on pieces of either colour except kings.
            for slot in KNIGHT..=QUEEN {
                let pt = slot - PAWN;
                for_each_bit(bbs[col] & bbs[slot], |from| {
                    let attacks = match slot {
                        KNIGHT => Attacks::knight(from),
                        BISHOP => Attacks::bishop(from, occ),
                        ROOK => Attacks::rook(from, occ),
                        _ => Attacks::queen(from, occ),
                    };
                    for_each_bit(attacks & targets, |to| {
                        let (d_pt, d_col) = piece_at[to];
                        if let Some(i) = self.threat_index(pt, col, from, to, d_pt, d_col, orient) {
                            f(i);
                        }
                    });
                });
            }
        }
    }

    /// K32H3 for the perspective in slot WHITE (real features only).
    pub fn k32h3(&self, bbs: &[u64; 8], mut f: impl FnMut(usize)) {
        let (ksq, orient) = orientation(bbs);
        let kb = KING_BUCKETS[ksq ^ orient];
        debug_assert!(kb >= 0);
        let state = if bbs[BLACK] & bbs[QUEEN] != 0 {
            2
        } else if (bbs[ROOK] | bbs[QUEEN]) != 0 {
            1
        } else {
            0
        };
        let bucket = state * 32 + kb as usize;
        for col in [WHITE, BLACK] {
            for slot in PAWN..=KING {
                let p_idx = (slot - PAWN) * 2 + col;
                for_each_bit(bbs[col] & bbs[slot], |sq| f((sq ^ orient) + p_idx * 64 + bucket * 768));
            }
        }
    }

    /// The factoriser's virtual inputs (0..768): the same piece-square with
    /// the king bucket left out, so all buckets share what they have in common.
    pub fn k32h3_virtual(&self, bbs: &[u64; 8], mut f: impl FnMut(usize)) {
        let (_, orient) = orientation(bbs);
        for col in [WHITE, BLACK] {
            for slot in PAWN..=KING {
                let p_idx = (slot - PAWN) * 2 + col;
                for_each_bit(bbs[col] & bbs[slot], |sq| f((sq ^ orient) + p_idx * 64));
            }
        }
    }

    /// PP_3Wide for the perspective in slot WHITE.
    pub fn pawn_pairs(&self, bbs: &[u64; 8], mut f: impl FnMut(usize)) {
        let (_, orient) = orientation(bbs);
        let all_pawns = bbs[PAWN];
        for col in [WHITE, BLACK] {
            for_each_bit(bbs[col] & bbs[PAWN], |from| {
                for_each_bit(pawn_pair_mask(from) & all_pawns, |to| {
                    if from < to {
                        return;
                    }
                    let paired = if bbs[WHITE] & (1u64 << to) != 0 { WHITE } else { BLACK };
                    let (fo, tobar) = (from ^ orient, to ^ orient);
                    if !(8..56).contains(&fo) || !(8..56).contains(&tobar) {
                        return;
                    }
                    let id_a = 48 * col + fo - 8;
                    let id_b = 48 * paired + tobar - 8;
                    let (hi, lo) = (id_a.max(id_b), id_a.min(id_b));
                    f(hi * (hi - 1) / 2 + lo);
                });
            });
        }
    }
}
