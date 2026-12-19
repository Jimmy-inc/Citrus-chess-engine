// nnue.h - the NNUE evaluation from train_nnue.py, in integers, with an
// incrementally updated accumulator.
//
// Network: (768 -> H) x 2 -> 1, SCReLU. Weights come from export_nnue.py,
// already quantised (feature transformer x QA = 255, output x QB = 64).
//
// The accumulator holds, for each colour's point of view, the bias plus the
// sum of the weight rows of every piece on the board. A piece's row, seen
// from colour p:
//     (piece colour == p ? 0 : 384) + type * 64 + (p == White ? sq : sq ^ 56)
// so each side sees its own pieces first and the board from its own end -
// the same indexing as train_nnue.features. A move changes only a few
// pieces, so instead of summing ~30 rows again, the child's accumulator is
// the parent's plus the rows of the pieces that appeared and minus the rows
// of those that left: 2 rows for a quiet move, 3 for a capture, 4 for
// castling. That is the "efficiently updatable" in the name.
//
// The evaluation reads the side to move's half first, then the other's:
//     sum over i of clamp(acc, 0, QA)^2 * w[i]  -> / QA -> + bias -> * K / (QA*QB)
// giving centipawns from the side to move's point of view, exactly as the
// Python reference in export_nnue.py computes it.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "chess.h"

namespace nnue {

const int QA = 255, QB = 64, MAX_H = 1024;

struct Net {
    int hidden = 0, K = 400;
    std::vector<int16_t> ft_w;     // [768][hidden]
    std::vector<int16_t> ft_b;     // [hidden]
    std::vector<int16_t> out_w;    // [2 * hidden]: side to move, then the other
    int32_t out_b = 0;

    void load(const std::string &path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("cannot open " + path);
        char magic[4];
        int32_t head[3];
        in.read(magic, 4);
        in.read(reinterpret_cast<char *>(head), sizeof head);
        if (std::memcmp(magic, "CNUE", 4) != 0 || head[0] != 1)
            throw std::runtime_error(path + " is not an export_nnue.py file");
        hidden = head[1];
        K = head[2];
        if (hidden <= 0 || hidden > MAX_H || hidden % 16 != 0)
            throw std::runtime_error("unsupported hidden size " + std::to_string(hidden));
        ft_w.resize(size_t(768) * hidden);
        ft_b.resize(hidden);
        out_w.resize(size_t(2) * hidden);
        in.read(reinterpret_cast<char *>(ft_w.data()), ft_w.size() * 2);
        in.read(reinterpret_cast<char *>(ft_b.data()), ft_b.size() * 2);
        in.read(reinterpret_cast<char *>(out_w.data()), out_w.size() * 2);
        in.read(reinterpret_cast<char *>(&out_b), 4);
        if (!in) throw std::runtime_error(path + " is truncated");
    }
};

inline int feature(int view, int colour, int type, int sq) {
    return (colour == view ? 0 : 384) + type * 64 + (view == ch::WHITE ? sq : sq ^ 56);
}

struct Accumulator {
    alignas(64) int16_t v[2][MAX_H];     // [point of view][neuron]
};

// The bias plus every piece's row, from scratch.
inline void refresh(const Net &net, const ch::Board &b, Accumulator &acc) {
    const int H = net.hidden;
    for (int view = 0; view < 2; ++view) {
        int16_t *a = acc.v[view];
        std::memcpy(a, net.ft_b.data(), H * sizeof(int16_t));
        for (int s = 0; s < 64; ++s) {
            int p = b.sq[s];
            if (p < 0) continue;
            const int16_t *w = &net.ft_w[size_t(feature(view, p / 6, p % 6, s)) * H];
            for (int i = 0; i < H; ++i) a[i] += w[i];
        }
    }
}

// What a move changes, as (colour, type, square) triples: at most two pieces
// appear (the mover on its new square, a castling rook) and two leave (the
// mover's old square, a captured piece or the castling rook's corner).
struct Delta {
    int n_add = 0, n_sub = 0;
    int add[2][3], sub[2][3];
};

// Must be called on the board BEFORE the move is made.
inline Delta delta(const ch::Board &b, ch::Move m) {
    Delta d;
    int us = b.side, p = b.sq[m.from], pt = p % 6;
    auto add = [&](int c, int t, int s) { int *x = d.add[d.n_add++]; x[0] = c; x[1] = t; x[2] = s; };
    auto sub = [&](int c, int t, int s) { int *x = d.sub[d.n_sub++]; x[0] = c; x[1] = t; x[2] = s; };
    sub(us, pt, m.from);
    add(us, m.promo ? m.promo - 1 : pt, m.to);
    if (pt == ch::PAWN && m.to == b.ep && ch::file_of(m.from) != ch::file_of(m.to) && b.sq[m.to] < 0)
        sub(us ^ 1, ch::PAWN, m.to + (us == ch::WHITE ? -8 : 8));       // en passant
    else if (b.sq[m.to] >= 0)
        sub(us ^ 1, b.sq[m.to] % 6, m.to);
    if (pt == ch::KING && (m.to - m.from == 2 || m.from - m.to == 2)) {
        sub(us, ch::ROOK, m.to > m.from ? m.from + 3 : m.from - 4);
        add(us, ch::ROOK, m.to > m.from ? m.from + 1 : m.from - 1);
    }
    return d;
}

// child = parent + rows that appeared - rows that left, in one pass per view.
inline void update(const Net &net, const Accumulator &parent, Accumulator &child, const Delta &d) {
    const int H = net.hidden;
    for (int view = 0; view < 2; ++view) {
        const int16_t *a0 = d.n_add > 0 ? &net.ft_w[size_t(feature(view, d.add[0][0], d.add[0][1], d.add[0][2])) * H] : nullptr;
        const int16_t *a1 = d.n_add > 1 ? &net.ft_w[size_t(feature(view, d.add[1][0], d.add[1][1], d.add[1][2])) * H] : nullptr;
        const int16_t *s0 = &net.ft_w[size_t(feature(view, d.sub[0][0], d.sub[0][1], d.sub[0][2])) * H];
        const int16_t *s1 = d.n_sub > 1 ? &net.ft_w[size_t(feature(view, d.sub[1][0], d.sub[1][1], d.sub[1][2])) * H] : nullptr;
        const int16_t *src = parent.v[view];
        int16_t *dst = child.v[view];
        // The common cases get their own loops so the compiler vectorises
        // each without branches inside.
        if (d.n_add == 1 && d.n_sub == 1)
            for (int i = 0; i < H; ++i) dst[i] = src[i] + a0[i] - s0[i];
        else if (d.n_add == 1 && d.n_sub == 2)
            for (int i = 0; i < H; ++i) dst[i] = src[i] + a0[i] - s0[i] - s1[i];
        else if (d.n_add == 2 && d.n_sub == 2)
            for (int i = 0; i < H; ++i) dst[i] = src[i] + a0[i] + a1[i] - s0[i] - s1[i];
        else {
            for (int i = 0; i < H; ++i) dst[i] = src[i];
            for (int k = 0; k < d.n_add; ++k) {
                const int16_t *w = &net.ft_w[size_t(feature(view, d.add[k][0], d.add[k][1], d.add[k][2])) * H];
                for (int i = 0; i < H; ++i) dst[i] += w[i];
            }
            for (int k = 0; k < d.n_sub; ++k) {
                const int16_t *w = &net.ft_w[size_t(feature(view, d.sub[k][0], d.sub[k][1], d.sub[k][2])) * H];
                for (int i = 0; i < H; ++i) dst[i] -= w[i];
            }
        }
    }
}

// Centipawns from the side to move's point of view.
inline int evaluate(const Net &net, const Accumulator &acc, int side) {
    const int H = net.hidden;
    int64_t sum = 0;
    for (int half = 0; half < 2; ++half) {
        const int16_t *a = acc.v[half == 0 ? side : side ^ 1];
        const int16_t *w = &net.out_w[size_t(half) * H];
        // Each term is at most 255^2 * 127 = 8.3M, so a block of 16 fits an
        // int32 with room to spare; blocks are summed in 64 bits.
        for (int i0 = 0; i0 < H; i0 += 16) {
            int32_t block = 0;
            for (int i = i0; i < i0 + 16; ++i) {
                int32_t x = std::min<int32_t>(std::max<int32_t>(a[i], 0), QA);
                block += x * x * w[i];
            }
            sum += block;
        }
    }
    return int((sum / QA + net.out_b) * net.K / (QA * QB));
}

}  // namespace nnue
