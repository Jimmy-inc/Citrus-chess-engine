// cnnue.h - the Citrus "frontier" NNUE (nnue/ in this repo, trained with
// bullet): Stockfish's input features, an int16 accumulator updated by
// differences, and the small layers.
//
// Inputs per point of view (see nnue/src/features.rs, which this mirrors and
// which is checked index for index against Stockfish's nnue-pytorch):
//   K32H3        73,728  piece-square relative to our king, board mirrored so
//                        the king is on files e-h, x 3 material states
//   Full_Threats 59,808  "piece A on s attacks piece B on t"
//   PP_3Wide      4,560  pawns on the same or adjacent files, in pairs
// Each point of view sees the board with its own pieces as "ours" and itself
// playing up the board (Black's view is the board flipped vertically with
// colours swapped), so one set of feature functions serves both.
//
// Network (nnue/src/bin/train.rs):
//   acc[view] = bias + rows of all active K32H3 (int16) and threat/pawn-pair
//               (int8) features                        1024 per view, x 255
//   pairwise: clamp(acc[i], 0, 255) * clamp(acc[i + 512], 0, 255) >> 8,
//             side to move's 512 then the other's      -> 1024 x uint8
//   layer stack b = (pieces - 1) / 4:
//     L1 int8  1024 -> 16       z = (sum + 2 * bias) / 32768
//     [clamp(z, 0, 1), clamp(z^2, 0, 1)]               -> 32
//     L2       32 -> 32, clamp(0, 1)                   (float)
//     L3       32 -> 1                                 (float)
//   centipawns = output * 400, from the side to move's point of view.
// The L1 scale follows from the trainer's quantisation: FT values x 255,
// the pairwise product >> 8, L1 weights x 128 / (255/256)^2, L1 bias x 16384.
//
// Weights: bullet's quantised.bin, tensors back to back, each column-major
// (all of one input's weights together), padded to a multiple of 64 bytes.
//
// Incremental updates: each node regenerates its sorted feature lists and
// applies only the difference from its parent's lists to the parent's
// accumulator. Correct by construction (no special cases for discovered
// attacks or castling); a change of king bucket, material state or mirror
// side rebuilds that view from scratch.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "chess.h"

namespace cnnue {

const int L1 = 1024, HALF = 512, STACKS = 8;
const int K_INPUTS = 768 * 96, THREAT_INPUTS = 59808, PP_INPUTS = 4560;
const int TP_INPUTS = THREAT_INPUTS + PP_INPUTS;
const int K_MAX = 32, TP_MAX = 128 + 100;
const int SCALE = 400;

// ---------------------------------------------------------------- features

// Bitboards from one point of view: [0] ours, [1] theirs, [2..7] P N B R Q K
// (both colours), oriented so "we" play up the board.
using Bbs = ch::U64[8];

inline void view_bitboards(const ch::Board &b, int view, Bbs out) {
    auto flip = [view](ch::U64 x) { return view == ch::WHITE ? x : __builtin_bswap64(x); };
    out[0] = flip(b.occ[view]);
    out[1] = flip(b.occ[view ^ 1]);
    for (int t = 0; t < 6; ++t) out[2 + t] = flip(b.pcs[0][t] | b.pcs[1][t]);
}

struct Tables {
    int threat_off[10][66];
    ch::U64 pseudo[5][64];      // knight..queen on an empty board (index 1..4)
    ch::U64 pawn_att[2][64];
    Tables() {
        const ch::Tables &t = ch::T();
        for (int s = 0; s < 64; ++s) {
            pseudo[1][s] = t.knight[s];
            pseudo[2][s] = ch::bishop_att(s, 0);
            pseudo[3][s] = ch::rook_att(s, 0);
            pseudo[4][s] = pseudo[2][s] | pseudo[3][s];
            pawn_att[0][s] = t.pawn_att[0][s];
            pawn_att[1][s] = t.pawn_att[1][s];
        }
        static const int valid[6] = {4, 10, 8, 8, 10, 0};
        int piece_offset = 0;
        for (int piece = 0; piece < 10; ++piece) {
            int colour = piece / 5, pt = piece % 5;
            threat_off[piece][65] = piece_offset;
            int square_offset = 0;
            for (int from = 0; from < 64; ++from) {
                threat_off[piece][from] = square_offset;
                if (pt == 0) {
                    if (from >= 8 && from < 56) square_offset += ch::popcount(pawn_att[colour][from]);
                } else {
                    square_offset += ch::popcount(pseudo[pt][from]);
                }
            }
            threat_off[piece][64] = square_offset;
            piece_offset += valid[pt] * square_offset;
        }
        if (piece_offset != THREAT_INPUTS) throw std::runtime_error("threat feature count");
    }
};
inline const Tables &TB() { static Tables t; return t; }

static const int KING_BUCKETS[64] = {
    -1, -1, -1, -1, 31, 30, 29, 28,  -1, -1, -1, -1, 27, 26, 25, 24,
    -1, -1, -1, -1, 23, 22, 21, 20,  -1, -1, -1, -1, 19, 18, 17, 16,
    -1, -1, -1, -1, 15, 14, 13, 12,  -1, -1, -1, -1, 11, 10,  9,  8,
    -1, -1, -1, -1,  7,  6,  5,  4,  -1, -1, -1, -1,  3,  2,  1,  0};
static const int MAP[6][6] = {
    {-1, 0, -1, 1, -1, -1}, {0, 1, 2, 3, 4, -1}, {0, 1, 2, 3, -1, -1},
    {0, 1, 2, 3, -1, -1},   {0, 1, 2, 3, 4, -1}, {-1, -1, -1, -1, -1, -1}};
static const int VALID_TARGETS[6] = {4, 10, 8, 8, 10, 0};

inline int orientation(const Bbs b) { return (ch::lsb(b[0] & b[7]) & 7) < 4 ? 7 : 0; }

// Everything that, when it changes, changes every K32H3 index: the king's
// bucket, the material state and the mirror side.
inline int bucket_key(const Bbs b) {
    int ksq = ch::lsb(b[0] & b[7]), o = (ksq & 7) < 4 ? 7 : 0;
    int state = (b[1] & b[6]) ? 2 : (b[5] | b[6]) ? 1 : 0;
    return ((state * 32 + KING_BUCKETS[ksq ^ o]) << 1) | (o ? 1 : 0);
}

inline int threat_index(int a_pt, int a_col, int from, int to, int d_pt, int d_col, int o) {
    from ^= o; to ^= o;
    int slot = MAP[a_pt][d_pt];
    if (slot < 0) return -1;
    bool enemy = a_col != d_col;
    if (a_pt == d_pt && (enemy || a_pt != 0) && from < to) return -1;
    const Tables &t = TB();
    ch::U64 attacks = a_pt == 0 ? t.pawn_att[a_col][from] : t.pseudo[a_pt][from];
    const int *off = t.threat_off[a_col * 5 + a_pt];
    return off[65] + (d_col * (VALID_TARGETS[a_pt] / 2) + slot) * off[64] + off[from]
           + ch::popcount(attacks & ((1ULL << to) - 1));
}

// K32H3, sorted. Returns the count.
inline int k32h3(const Bbs b, uint32_t *out) {
    int ksq = ch::lsb(b[0] & b[7]), o = (ksq & 7) < 4 ? 7 : 0;
    int state = (b[1] & b[6]) ? 2 : (b[5] | b[6]) ? 1 : 0;
    int bucket = state * 32 + KING_BUCKETS[ksq ^ o];
    int n = 0;
    for (int col = 0; col < 2; ++col)
        for (int t = 0; t < 6; ++t) {
            ch::U64 x = b[col] & b[2 + t];
            while (x) out[n++] = (ch::pop_lsb(x) ^ o) + (t * 2 + col) * 64 + bucket * 768;
        }
    std::sort(out, out + n);
    return n;
}

// Full_Threats then PP_3Wide (offset by THREAT_INPUTS), sorted.
inline int threats_and_pairs(const Bbs b, uint32_t *out) {
    const Tables &t = TB();
    int o = orientation(b), n = 0;
    ch::U64 occ = b[0] | b[1], targets = occ & ~b[7], pawns = b[2];
    // Targets are never kings, so a pawn-to-queen is always found; the loop
    // stops at 5 (king) only to keep every index in range.
    auto piece_at = [&](int s, int &pt, int &col) {
        col = (b[0] >> s) & 1 ? 0 : 1;
        for (pt = 0; pt < 5; ++pt) if ((b[2 + pt] >> s) & 1) return;
    };
    for (int col = 0; col < 2; ++col) {
        ch::U64 ps = b[col] & pawns;
        while (ps) {
            int from = ch::pop_lsb(ps);
            ch::U64 att = t.pawn_att[col][from] & targets & ~pawns;
            while (att) {
                int to = ch::pop_lsb(att), d_pt, d_col;
                piece_at(to, d_pt, d_col);
                int i = threat_index(0, col, from, to, d_pt, d_col, o);
                if (i >= 0) out[n++] = i;
            }
        }
        for (int pt = 1; pt <= 4; ++pt) {
            ch::U64 ps2 = b[col] & b[2 + pt];
            while (ps2) {
                int from = ch::pop_lsb(ps2);
                ch::U64 att = pt == 1 ? t.pseudo[1][from]
                            : pt == 2 ? ch::bishop_att(from, occ)
                            : pt == 3 ? ch::rook_att(from, occ)
                                      : ch::bishop_att(from, occ) | ch::rook_att(from, occ);
                att &= targets;
                while (att) {
                    int to = ch::pop_lsb(att), d_pt, d_col;
                    piece_at(to, d_pt, d_col);
                    int i = threat_index(pt, col, from, to, d_pt, d_col, o);
                    if (i >= 0) out[n++] = i;
                }
            }
        }
    }
    // pawn pairs
    const ch::U64 FILE_A = 0x0101010101010101ULL;
    for (int col = 0; col < 2; ++col) {
        ch::U64 ps = b[col] & pawns;
        while (ps) {
            int from = ch::pop_lsb(ps), f = from & 7;
            ch::U64 files = FILE_A << f;
            if (f > 0) files |= FILE_A << (f - 1);
            if (f < 7) files |= FILE_A << (f + 1);
            ch::U64 mask = files & ~0xFFULL & ~(0xFFULL << 56) & ~(1ULL << from);
            ch::U64 tg = mask & pawns;
            while (tg) {
                int to = ch::pop_lsb(tg);
                if (from < to) continue;
                int paired = (b[0] >> to) & 1 ? 0 : 1;
                int fo = from ^ o, tob = to ^ o;
                if (fo < 8 || fo >= 56 || tob < 8 || tob >= 56) continue;
                int a = 48 * col + fo - 8, c = 48 * paired + tob - 8;
                int hi = std::max(a, c), lo = std::min(a, c);
                out[n++] = THREAT_INPUTS + hi * (hi - 1) / 2 + lo;
            }
        }
    }
    std::sort(out, out + n);
    return n;
}

// ---------------------------------------------------------------- network

// The network's shape after the shared accumulator. c1 (train.rs) is one
// head of 16/32 and no gate; committee nets (train_moe.rs) have K experts of
// L2/L3, a gate per layer stack or shared, optionally with a hidden layer. A
// committee net's shape is read from X.cnue.arch beside it, e.g.
//     experts 4 l2 32 l3 64 gate shared hidden 0
struct Arch {
    int experts = 1, l2 = 16, l3 = 32, hidden = 0;
    bool gate = false, shared = false;   // gate: the file has gate tensors

    long long file_bytes() const {
        long long n = 2LL * K_INPUTS * L1 + 1LL * TP_INPUTS * L1 + 2LL * L1;
        n += 1LL * L1 * STACKS * experts * l2 + 4LL * STACKS * experts * l2;      // l1
        int per = shared ? 1 : STACKS;
        if (gate) {
            int g1 = hidden > 0 ? hidden : experts;
            n += 1LL * L1 * per * g1 + 4LL * per * g1;                               // gate / gate1
            if (hidden > 0) n += 4LL * hidden * per * experts + 4LL * per * experts; // gate2
        }
        n += experts * (4LL * 2 * l2 * STACKS * l3 + 4LL * STACKS * l3 + 4LL * l3 * STACKS + 4LL * STACKS);
        return (n + 63) / 64 * 64;
    }
    std::string text() const {
        return "experts " + std::to_string(experts) + " l2 " + std::to_string(l2) + " l3 " + std::to_string(l3)
               + (gate ? std::string(" gate ") + (shared ? "shared" : "per-stack") + " hidden " + std::to_string(hidden)
                       : std::string(" no gate"));
    }
};

struct Net {
    Arch a;
    std::vector<int16_t> wk;     // [K_INPUTS][L1]
    std::vector<int8_t> wtp;     // [TP_INPUTS][L1]
    std::vector<int16_t> btp;    // [L1]
    std::vector<int8_t> w1;      // [STACKS][experts * l2][L1]
    std::vector<int32_t> b1;     // [STACKS * experts * l2]
    std::vector<int8_t> wg1;     // [per][g1][L1], g1 = hidden or experts
    std::vector<int32_t> bg1;    // [per * g1]
    std::vector<float> wg2, bg2; // [per][experts][hidden], [per * experts]
    // per expert: [STACKS][l3][2 * l2], [STACKS * l3], [STACKS][l3], [STACKS]
    std::vector<std::vector<float>> w2, b2, w3, b3;

    void load(const std::string &path) {
        std::ifstream arch(path + ".arch");
        if (arch) {
            std::string key, val;
            a.gate = true;
            while (arch >> key >> val) {
                if (key == "experts") a.experts = std::stoi(val);
                else if (key == "l2") a.l2 = std::stoi(val);
                else if (key == "l3") a.l3 = std::stoi(val);
                else if (key == "hidden") a.hidden = std::stoi(val);
                else if (key == "gate") a.shared = val == "shared";
            }
        }
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error("cannot open " + path);
        long long size = in.tellg();
        if (size != a.file_bytes())
            throw std::runtime_error(path + ": " + std::to_string(size) + " bytes, expected "
                                     + std::to_string(a.file_bytes()) + " for " + a.text()
                                     + (arch ? "" : " (no .arch file: c1's shape assumed)"));
        in.seekg(0);
        auto rd = [&](void *p, size_t n) { in.read(reinterpret_cast<char *>(p), n); };
        const int K = a.experts, per = a.shared ? 1 : STACKS, g1 = a.hidden > 0 ? a.hidden : K;
        wk.resize(size_t(K_INPUTS) * L1);   rd(wk.data(), wk.size() * 2);
        wtp.resize(size_t(TP_INPUTS) * L1); rd(wtp.data(), wtp.size());
        btp.resize(L1);                     rd(btp.data(), L1 * 2);
        // column-major (output fastest) -> [output][input]
        auto load_i8 = [&](std::vector<int8_t> &w, std::vector<int32_t> &b, int outs) {
            std::vector<int8_t> f(size_t(L1) * outs); rd(f.data(), f.size());
            b.resize(outs); rd(b.data(), outs * 4);
            w.resize(size_t(outs) * L1);
            for (int i = 0; i < L1; ++i)
                for (int o = 0; o < outs; ++o) w[size_t(o) * L1 + i] = f[size_t(i) * outs + o];
        };
        auto load_f = [&](std::vector<float> &w, std::vector<float> &b, int ins, int outs, double wq, double bq) {
            std::vector<int32_t> f(size_t(ins) * outs); rd(f.data(), f.size() * 4);
            std::vector<int32_t> bi(outs); rd(bi.data(), outs * 4);
            w.resize(size_t(outs) * ins); b.resize(outs);
            for (int i = 0; i < ins; ++i)
                for (int o = 0; o < outs; ++o) w[size_t(o) * ins + i] = float(f[size_t(i) * outs + o] / wq);
            for (int o = 0; o < outs; ++o) b[o] = float(bi[o] / bq);
        };
        const double Q = 64;
        load_i8(w1, b1, STACKS * K * a.l2);
        if (a.gate) {
            load_i8(wg1, bg1, per * g1);
            if (a.hidden > 0) load_f(wg2, bg2, a.hidden, per * K, Q, Q * Q * Q);
        }
        w2.resize(K); b2.resize(K); w3.resize(K); b3.resize(K);
        for (int x = 0; x < K; ++x) {
            load_f(w2[x], b2[x], 2 * a.l2, STACKS * a.l3, Q, Q * Q * Q);
            load_f(w3[x], b3[x], a.l3, STACKS, Q, Q * Q * Q * Q);
        }
        if (!in) throw std::runtime_error(path + " is truncated");
        TB();
    }
};

// One view's accumulator together with the feature lists it was built from.
struct View {
    alignas(64) int16_t v[L1];
    uint32_t k[K_MAX], tp[TP_MAX];
    int nk = 0, ntp = 0, key = -1;
};

struct Accumulator {
    View view[2];
};

inline void add_row16(int16_t *a, const int16_t *w) { for (int i = 0; i < L1; ++i) a[i] += w[i]; }
inline void sub_row16(int16_t *a, const int16_t *w) { for (int i = 0; i < L1; ++i) a[i] -= w[i]; }
inline void add_row8(int16_t *a, const int8_t *w) { for (int i = 0; i < L1; ++i) a[i] += w[i]; }
inline void sub_row8(int16_t *a, const int8_t *w) { for (int i = 0; i < L1; ++i) a[i] -= w[i]; }

inline void build(const Net &net, View &w) {
    std::memcpy(w.v, net.btp.data(), sizeof w.v);
    for (int i = 0; i < w.nk; ++i) add_row16(w.v, &net.wk[size_t(w.k[i]) * L1]);
    for (int i = 0; i < w.ntp; ++i) add_row8(w.v, &net.wtp[size_t(w.tp[i]) * L1]);
}

inline void lists(const ch::Board &b, int view, View &w) {
    Bbs bb;
    view_bitboards(b, view, bb);
    w.key = bucket_key(bb);
    w.nk = k32h3(bb, w.k);
    w.ntp = threats_and_pairs(bb, w.tp);
}

inline void refresh(const Net &net, const ch::Board &b, Accumulator &acc) {
    for (int v = 0; v < 2; ++v) {
        lists(b, v, acc.view[v]);
        build(net, acc.view[v]);
    }
}

// Walks two sorted lists; calls add(x) for x only in `now`, sub(x) for x only in `was`.
template <class A, class S>
inline void diff(const uint32_t *was, int nw, const uint32_t *now, int nn, A add, S sub) {
    int i = 0, j = 0;
    while (i < nw || j < nn) {
        if (j == nn || (i < nw && was[i] < now[j])) sub(was[i++]);
        else if (i == nw || now[j] < was[i]) add(now[j++]);
        else { ++i; ++j; }
    }
}

// The child's accumulator from its parent's, for the board after the move.
inline void update(const Net &net, const Accumulator &parent, Accumulator &child, const ch::Board &after) {
    for (int v = 0; v < 2; ++v) {
        const View &p = parent.view[v];
        View &c = child.view[v];
        lists(after, v, c);
        if (c.key != p.key) { build(net, c); continue; }
        std::memcpy(c.v, p.v, sizeof c.v);
        diff(p.k, p.nk, c.k, c.nk,
             [&](uint32_t f) { add_row16(c.v, &net.wk[size_t(f) * L1]); },
             [&](uint32_t f) { sub_row16(c.v, &net.wk[size_t(f) * L1]); });
        diff(p.tp, p.ntp, c.tp, c.ntp,
             [&](uint32_t f) { add_row8(c.v, &net.wtp[size_t(f) * L1]); },
             [&](uint32_t f) { sub_row8(c.v, &net.wtp[size_t(f) * L1]); });
    }
}

// The gate's weights (sum to 1) for this position, and the raw output.
inline float forward(const Net &net, const Accumulator &acc, const ch::Board &b, float *gate_out = nullptr) {
    const Arch &a = net.a;
    const int K = a.experts;
    alignas(64) uint8_t u[L1];
    for (int h = 0; h < 2; ++h) {
        const int16_t *v = acc.view[h == 0 ? b.side : b.side ^ 1].v;
        for (int i = 0; i < HALF; ++i) {
            int c0 = std::min(std::max<int>(v[i], 0), 255), c1 = std::min(std::max<int>(v[i + HALF], 0), 255);
            u[h * HALF + i] = uint8_t((c0 * c1) >> 8);
        }
    }
    int stack = (ch::popcount(b.all()) - 1) / 4;
    // a uint8 x int8 dot product, then the L1 scale: (sum + 2 * bias) / 32768
    auto l1 = [&](const int8_t *w, int32_t bias) {
        int32_t s = 0;
        for (int i = 0; i < L1; ++i) s += int32_t(w[i]) * u[i];
        return float(s + 2 * bias) / 32768.0f;
    };
    // the gate
    float g[64];
    if (!a.gate || K == 1) {
        for (int x = 0; x < K; ++x) g[x] = 1.0f / K;
    } else {
        int gs = a.shared ? 0 : stack, g1 = a.hidden > 0 ? a.hidden : K;
        float z[64];
        if (a.hidden > 0) {
            float h[256];
            for (int j = 0; j < g1; ++j)
                h[j] = std::min(std::max(l1(&net.wg1[(size_t(gs) * g1 + j) * L1], net.bg1[gs * g1 + j]), 0.0f), 1.0f);
            for (int x = 0; x < K; ++x) {
                const float *w = &net.wg2[(size_t(gs) * K + x) * g1];
                float s = net.bg2[gs * K + x];
                for (int j = 0; j < g1; ++j) s += w[j] * h[j];
                z[x] = s;
            }
        } else {
            for (int x = 0; x < K; ++x) z[x] = l1(&net.wg1[(size_t(gs) * K + x) * L1], net.bg1[gs * K + x]);
        }
        float sum = 0;
        for (int x = 0; x < K; ++x) {
            float zb = 8.0f / (1.0f + std::exp(-0.25f * z[x])) - 4.0f;   // bounded to (-4, 4)
            g[x] = std::exp(zb);
            sum += g[x];
        }
        for (int x = 0; x < K; ++x) g[x] /= sum;
    }
    // the experts
    float out = 0;
    for (int x = 0; x < K; ++x) {
        float xin[2 * 128];
        for (int o = 0; o < a.l2; ++o) {
            int row = stack * K * a.l2 + x * a.l2 + o;
            float z = l1(&net.w1[size_t(row) * L1], net.b1[row]);
            xin[o] = std::min(std::max(z, 0.0f), 1.0f);
            xin[a.l2 + o] = std::min(z * z, 1.0f);
        }
        float y[256];
        for (int j = 0; j < a.l3; ++j) {
            const float *w = &net.w2[x][(size_t(stack) * a.l3 + j) * 2 * a.l2];
            float s = net.b2[x][stack * a.l3 + j];
            for (int i = 0; i < 2 * a.l2; ++i) s += w[i] * xin[i];
            y[j] = std::min(std::max(s, 0.0f), 1.0f);
        }
        const float *w = &net.w3[x][size_t(stack) * a.l3];
        float o3 = net.b3[x][stack];
        for (int j = 0; j < a.l3; ++j) o3 += w[j] * y[j];
        out += g[x] * o3;
    }
    if (gate_out) for (int x = 0; x < K; ++x) gate_out[x] = g[x];
    return out;
}

inline int evaluate(const Net &net, const Accumulator &acc, const ch::Board &b) {
    return int(std::lround(forward(net, acc, b) * SCALE));
}

}  // namespace cnnue
