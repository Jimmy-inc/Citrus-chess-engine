// chess.h - board representation, legal move generation, make/unmake,
// Zobrist hashing and FEN for the alpha-beta engine.
//
// Squares run a1 = 0 ... h8 = 63, the same numbering as python-chess, so
// moves and squares mean the same thing on both sides of the boundary.
// Piece types 0-5 are pawn, knight, bishop, rook, queen, king; colour 0 is
// White. Move generation is pseudo-legal followed by a make/check/unmake
// legality test: simple, easy to trust, and fast enough when a neural
// evaluation dominates the time per node.
#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <sstream>

namespace ch {

using U64 = uint64_t;

enum { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING };
enum { WHITE, BLACK };
const int NO_SQ = -1;

inline int popcount(U64 b) { return __builtin_popcountll(b); }
inline int lsb(U64 b) { return __builtin_ctzll(b); }
inline int pop_lsb(U64 &b) { int s = lsb(b); b &= b - 1; return s; }
inline U64 bit(int s) { return 1ULL << s; }
inline int file_of(int s) { return s & 7; }
inline int rank_of(int s) { return s >> 3; }

// A move: from, to, and promotion as a python-chess piece type (0 none,
// 2 knight, 3 bishop, 4 rook, 5 queen) so the policy lookup can use it
// unchanged. Castling is the king's two-square move (e1g1), as python-chess
// writes it.
struct Move {
    uint8_t from = 0, to = 0, promo = 0;
    bool operator==(const Move &o) const {
        return from == o.from && to == o.to && promo == o.promo;
    }
    bool operator!=(const Move &o) const { return !(*this == o); }
    bool null() const { return from == 0 && to == 0; }
    uint16_t pack() const { return from | (to << 6) | (promo << 12); }
    static Move unpack(uint16_t p) {
        Move m; m.from = p & 63; m.to = (p >> 6) & 63; m.promo = p >> 12;
        return m;
    }
};

inline std::string sq_name(int s) {
    return std::string(1, char('a' + file_of(s))) + char('1' + rank_of(s));
}

inline std::string move_uci(Move m) {
    std::string s = sq_name(m.from) + sq_name(m.to);
    static const char *p = "??nbrq";
    if (m.promo) s += p[m.promo];
    return s;
}

// ---------------------------------------------------------------- tables

struct Tables {
    U64 knight[64], king[64], pawn_att[2][64];
    U64 zob_piece[2][6][64], zob_castle[16], zob_ep[8], zob_side;
    int castle_mask[64];

    Tables() {
        for (int s = 0; s < 64; ++s) {
            int f = file_of(s), r = rank_of(s);
            knight[s] = king[s] = 0;
            const int kd[8][2] = {{1,2},{2,1},{2,-1},{1,-2},{-1,-2},{-2,-1},{-2,1},{-1,2}};
            for (auto &d : kd) {
                int nf = f + d[0], nr = r + d[1];
                if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) knight[s] |= bit(nr * 8 + nf);
            }
            for (int df = -1; df <= 1; ++df)
                for (int dr = -1; dr <= 1; ++dr) {
                    if (!df && !dr) continue;
                    int nf = f + df, nr = r + dr;
                    if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) king[s] |= bit(nr * 8 + nf);
                }
            pawn_att[WHITE][s] = pawn_att[BLACK][s] = 0;
            if (r < 7) {
                if (f > 0) pawn_att[WHITE][s] |= bit(s + 7);
                if (f < 7) pawn_att[WHITE][s] |= bit(s + 9);
            }
            if (r > 0) {
                if (f > 0) pawn_att[BLACK][s] |= bit(s - 9);
                if (f < 7) pawn_att[BLACK][s] |= bit(s - 7);
            }
            castle_mask[s] = 15;
        }
        // Castling bits as python-chess counts them for the encoding:
        // 1 white kingside, 2 white queenside, 4 black kingside, 8 black
        // queenside. Moving from or to a corner or king square clears them.
        castle_mask[4] &= ~3; castle_mask[7] &= ~1; castle_mask[0] &= ~2;
        castle_mask[60] &= ~12; castle_mask[63] &= ~4; castle_mask[56] &= ~8;

        U64 x = 0x9E3779B97F4A7C15ULL;
        auto rnd = [&x]() {
            x += 0x9E3779B97F4A7C15ULL;
            U64 z = x;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        for (int c = 0; c < 2; ++c)
            for (int t = 0; t < 6; ++t)
                for (int s = 0; s < 64; ++s) zob_piece[c][t][s] = rnd();
        for (int i = 0; i < 16; ++i) zob_castle[i] = rnd();
        for (int i = 0; i < 8; ++i) zob_ep[i] = rnd();
        zob_side = rnd();
    }
};

inline const Tables &T() { static Tables t; return t; }

inline U64 slide(int s, U64 occ, const int dirs[4][2]) {
    U64 att = 0;
    int f0 = file_of(s), r0 = rank_of(s);
    for (int i = 0; i < 4; ++i) {
        int f = f0 + dirs[i][0], r = r0 + dirs[i][1];
        while (f >= 0 && f < 8 && r >= 0 && r < 8) {
            int t = r * 8 + f;
            att |= bit(t);
            if (occ & bit(t)) break;
            f += dirs[i][0]; r += dirs[i][1];
        }
    }
    return att;
}
inline U64 bishop_att(int s, U64 occ) {
    static const int d[4][2] = {{1,1},{1,-1},{-1,1},{-1,-1}};
    return slide(s, occ, d);
}
inline U64 rook_att(int s, U64 occ) {
    static const int d[4][2] = {{1,0},{-1,0},{0,1},{0,-1}};
    return slide(s, occ, d);
}

// ---------------------------------------------------------------- board

struct Undo {
    int captured;      // piece type taken, -1 for none
    int castling, ep, halfmove;
    U64 key;
};

struct Board {
    U64 pcs[2][6] = {};
    U64 occ[2] = {};
    int sq[64];                  // -1, or colour * 6 + type
    int side = WHITE;
    int castling = 0;            // python-chess bit order, see Tables
    int ep = NO_SQ;              // set after every double push, as python-chess does
    int halfmove = 0, fullmove = 1;
    U64 key = 0;
    std::vector<U64> history;    // keys of earlier positions, for repetition
    std::vector<Undo> undos;

    Board() { set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"); }

    U64 all() const { return occ[0] | occ[1]; }
    int king_sq(int c) const { return lsb(pcs[c][KING]); }

    void put(int c, int t, int s) {
        pcs[c][t] |= bit(s); occ[c] |= bit(s); sq[s] = c * 6 + t;
        key ^= T().zob_piece[c][t][s];
    }
    void remove(int s) {
        int p = sq[s]; if (p < 0) return;
        int c = p / 6, t = p % 6;
        pcs[c][t] &= ~bit(s); occ[c] &= ~bit(s); sq[s] = -1;
        key ^= T().zob_piece[c][t][s];
    }

    U64 compute_key() const {
        U64 k = 0;
        for (int s = 0; s < 64; ++s)
            if (sq[s] >= 0) k ^= T().zob_piece[sq[s] / 6][sq[s] % 6][s];
        k ^= T().zob_castle[castling];
        if (ep != NO_SQ) k ^= T().zob_ep[file_of(ep)];
        if (side == BLACK) k ^= T().zob_side;
        return k;
    }

    bool set_fen(const std::string &fen) {
        for (auto &c : pcs) for (auto &b : c) b = 0;
        occ[0] = occ[1] = 0;
        for (int &s : sq) s = -1;
        history.clear(); undos.clear();
        std::istringstream in(fen);
        std::string placement, stm, cast, eps;
        in >> placement >> stm >> cast >> eps;
        halfmove = 0; fullmove = 1;
        in >> halfmove >> fullmove;
        int r = 7, f = 0;
        for (char c : placement) {
            if (c == '/') { --r; f = 0; continue; }
            if (c >= '1' && c <= '8') { f += c - '0'; continue; }
            int color = (c >= 'a') ? BLACK : WHITE;
            const char *types = "pnbrqk";
            const char *p = nullptr;
            for (const char *q = types; *q; ++q) if (*q == (c | 32)) p = q;
            if (!p || r < 0 || f > 7) return false;
            put(color, int(p - types), r * 8 + f);
            ++f;
        }
        side = (stm == "b") ? BLACK : WHITE;
        castling = 0;
        for (char c : cast) {
            if (c == 'K') castling |= 1;
            if (c == 'Q') castling |= 2;
            if (c == 'k') castling |= 4;
            if (c == 'q') castling |= 8;
        }
        ep = (eps.size() == 2) ? (eps[1] - '1') * 8 + (eps[0] - 'a') : NO_SQ;
        key = compute_key();
        return true;
    }

    bool attacked(int s, int by) const {
        const Tables &t = T();
        if (t.pawn_att[by ^ 1][s] & pcs[by][PAWN]) return true;
        if (t.knight[s] & pcs[by][KNIGHT]) return true;
        if (t.king[s] & pcs[by][KING]) return true;
        U64 o = all();
        if (bishop_att(s, o) & (pcs[by][BISHOP] | pcs[by][QUEEN])) return true;
        if (rook_att(s, o) & (pcs[by][ROOK] | pcs[by][QUEEN])) return true;
        return false;
    }
    bool in_check() const { return attacked(king_sq(side), side ^ 1); }

    bool is_capture(Move m) const {
        return sq[m.to] >= 0 || (sq[m.from] % 6 == PAWN && sq[m.from] >= 0 && m.to == ep
                                 && file_of(m.from) != file_of(m.to));
    }

    void pseudo_moves(std::vector<Move> &out, bool captures_only = false) const {
        const Tables &t = T();
        int us = side, them = side ^ 1;
        U64 own = occ[us], opp = occ[them], o = all();
        auto add = [&](int f, int to, int promo = 0) {
            Move m; m.from = f; m.to = to; m.promo = promo; out.push_back(m);
        };
        // pawns
        int fwd = us == WHITE ? 8 : -8;
        int start_rank = us == WHITE ? 1 : 6, promo_rank = us == WHITE ? 7 : 0;
        U64 pawns = pcs[us][PAWN];
        while (pawns) {
            int s = pop_lsb(pawns);
            int one = s + fwd;
            U64 caps = t.pawn_att[us][s] & opp;
            if (ep != NO_SQ && (t.pawn_att[us][s] & bit(ep))) caps |= bit(ep);
            while (caps) {
                int to = pop_lsb(caps);
                if (rank_of(to) == promo_rank)
                    for (int p = 5; p >= 2; --p) add(s, to, p);
                else add(s, to);
            }
            if (!(o & bit(one))) {
                if (rank_of(one) == promo_rank) {
                    for (int p = 5; p >= 2; --p) add(s, one, p);
                } else if (!captures_only) {
                    add(s, one);
                    if (rank_of(s) == start_rank && !(o & bit(one + fwd))) add(s, one + fwd);
                }
            }
        }
        U64 target = captures_only ? opp : ~own;
        for (int pt = KNIGHT; pt <= KING; ++pt) {
            U64 b = pcs[us][pt];
            while (b) {
                int s = pop_lsb(b);
                U64 att = pt == KNIGHT ? t.knight[s]
                        : pt == BISHOP ? bishop_att(s, o)
                        : pt == ROOK ? rook_att(s, o)
                        : pt == QUEEN ? (bishop_att(s, o) | rook_att(s, o))
                        : t.king[s];
                att &= target;
                while (att) add(s, pop_lsb(att));
            }
        }
        if (captures_only) return;
        // castling: rights, empty squares, rook present, and the king never
        // starts in, crosses or lands on an attacked square
        if (us == WHITE) {
            if ((castling & 1) && sq[4] == KING && sq[7] == ROOK && !(o & (bit(5) | bit(6)))
                && !attacked(4, BLACK) && !attacked(5, BLACK) && !attacked(6, BLACK))
                add(4, 6);
            if ((castling & 2) && sq[4] == KING && sq[0] == ROOK
                && !(o & (bit(1) | bit(2) | bit(3)))
                && !attacked(4, BLACK) && !attacked(3, BLACK) && !attacked(2, BLACK))
                add(4, 2);
        } else {
            if ((castling & 4) && sq[60] == 6 + KING && sq[63] == 6 + ROOK
                && !(o & (bit(61) | bit(62)))
                && !attacked(60, WHITE) && !attacked(61, WHITE) && !attacked(62, WHITE))
                add(60, 62);
            if ((castling & 8) && sq[60] == 6 + KING && sq[56] == 6 + ROOK
                && !(o & (bit(57) | bit(58) | bit(59)))
                && !attacked(60, WHITE) && !attacked(59, WHITE) && !attacked(58, WHITE))
                add(60, 58);
        }
    }

    void make(Move m) {
        const Tables &t = T();
        Undo u{-1, castling, ep, halfmove, key};
        history.push_back(key);
        int us = side, them = us ^ 1;
        int p = sq[m.from], pt = p % 6;
        bool is_ep = pt == PAWN && m.to == ep && file_of(m.from) != file_of(m.to);

        key ^= t.zob_castle[castling];
        if (ep != NO_SQ) key ^= t.zob_ep[file_of(ep)];

        if (is_ep) {
            int cap = m.to + (us == WHITE ? -8 : 8);
            u.captured = PAWN;
            remove(cap);
        } else if (sq[m.to] >= 0) {
            u.captured = sq[m.to] % 6;
            remove(m.to);
        }
        remove(m.from);
        put(us, m.promo ? m.promo - 1 : pt, m.to);

        if (pt == KING && (m.to - m.from == 2 || m.from - m.to == 2)) {
            int rf = m.to > m.from ? m.from + 3 : m.from - 4;
            int rt = m.to > m.from ? m.from + 1 : m.from - 1;
            remove(rf);
            put(us, ROOK, rt);
        }

        castling &= t.castle_mask[m.from] & t.castle_mask[m.to];
        ep = (pt == PAWN && (m.to - m.from == 16 || m.from - m.to == 16))
                 ? (m.from + m.to) / 2 : NO_SQ;
        halfmove = (pt == PAWN || u.captured >= 0) ? 0 : halfmove + 1;
        if (us == BLACK) ++fullmove;
        side = them;

        key ^= t.zob_castle[castling];
        if (ep != NO_SQ) key ^= t.zob_ep[file_of(ep)];
        key ^= t.zob_side;
        undos.push_back(u);
    }

    void unmake(Move m) {
        Undo u = undos.back(); undos.pop_back();
        history.pop_back();
        side ^= 1;
        int us = side;
        int moved = sq[m.to] % 6;
        remove(m.to);
        put(us, m.promo ? PAWN : moved, m.from);
        if (moved == KING && (m.to - m.from == 2 || m.from - m.to == 2)) {
            int rf = m.to > m.from ? m.from + 3 : m.from - 4;
            int rt = m.to > m.from ? m.from + 1 : m.from - 1;
            remove(rt);
            put(us, ROOK, rf);
        }
        if (u.captured >= 0) {
            bool was_ep = (m.promo ? PAWN : moved) == PAWN && m.to == u.ep
                          && file_of(m.from) != file_of(m.to);
            int cs = was_ep ? m.to + (us == WHITE ? -8 : 8) : m.to;
            put(us ^ 1, u.captured, cs);
        }
        if (us == BLACK) --fullmove;
        castling = u.castling; ep = u.ep; halfmove = u.halfmove; key = u.key;
    }

    // Passing the move, for null-move pruning. The halfmove clock restarts,
    // so a repetition is never counted across a null move.
    void make_null() {
        const Tables &t = T();
        undos.push_back(Undo{-1, castling, ep, halfmove, key});
        history.push_back(key);
        if (ep != NO_SQ) key ^= t.zob_ep[file_of(ep)];
        ep = NO_SQ;
        halfmove = 0;
        key ^= t.zob_side;
        side ^= 1;
    }
    void unmake_null() {
        Undo u = undos.back(); undos.pop_back();
        history.pop_back();
        side ^= 1;
        castling = u.castling; ep = u.ep; halfmove = u.halfmove; key = u.key;
    }

    bool has_pieces(int c) const {
        return (pcs[c][KNIGHT] | pcs[c][BISHOP] | pcs[c][ROOK] | pcs[c][QUEEN]) != 0;
    }

    // A move is legal if, once made, the mover's king is not attacked.
    void legal_moves(std::vector<Move> &out, bool captures_only = false) {
        std::vector<Move> pseudo;
        pseudo.reserve(64);
        pseudo_moves(pseudo, captures_only);
        out.clear();
        int us = side;
        for (Move m : pseudo) {
            make(m);
            if (!attacked(king_sq(us), us ^ 1)) out.push_back(m);
            unmake(m);
        }
    }

    // Draw by repetition within reach: the same key earlier with the same
    // side to move, since the last capture or pawn move. twice = a single
    // earlier occurrence counts (used inside the search).
    bool repeated(int times = 1) const {
        int seen = 0;
        int n = int(history.size());
        for (int i = n - 2; i >= 0 && i >= n - halfmove; i -= 2)
            if (history[i] == key && ++seen >= times) return true;
        return false;
    }

    bool insufficient() const {
        if (pcs[0][PAWN] | pcs[1][PAWN] | pcs[0][ROOK] | pcs[1][ROOK]
            | pcs[0][QUEEN] | pcs[1][QUEEN]) return false;
        int minors = popcount(pcs[0][KNIGHT] | pcs[1][KNIGHT] | pcs[0][BISHOP] | pcs[1][BISHOP]);
        return minors <= 1;
    }

    Move parse_uci(const std::string &s) {
        std::vector<Move> moves;
        legal_moves(moves);
        for (Move m : moves) if (move_uci(m) == s) return m;
        // king-onto-rook castling spelling (e1h1), as some GUIs send it
        for (Move m : moves)
            if (sq[m.from] % 6 == KING && s.size() >= 4) {
                int to = (s[3] - '1') * 8 + (s[2] - 'a');
                if (m.from == (s[1] - '1') * 8 + (s[0] - 'a') && sq[to] >= 0
                    && sq[to] / 6 == side && sq[to] % 6 == ROOK
                    && ((to > m.from) == (m.to > m.from)) && (m.to - m.from == 2 || m.from - m.to == 2))
                    return m;
            }
        return Move{};
    }
};

inline U64 perft(Board &b, int depth) {
    std::vector<Move> moves;
    b.legal_moves(moves);
    if (depth == 1) return moves.size();
    U64 n = 0;
    for (Move m : moves) { b.make(m); n += perft(b, depth - 1); b.unmake(m); }
    return n;
}

}  // namespace ch
