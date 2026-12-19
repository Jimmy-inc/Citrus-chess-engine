// net.h - the v2 network's forward pass, for positions in batches.
//
// Weights come from export_net.py with BatchNorm already folded in, so a
// layer is a convolution plus bias. Activations are stored channel-major
// across the batch, [channel][position * 64 + square], which makes every
// convolution one matrix multiply: a 3x3 convolution gathers each square's
// 3x3 neighbourhood into columns (im2col) and multiplies by the weights as
// a (C_out x C_in*9) matrix. On macOS that multiply goes to Accelerate,
// which runs it on the M-series matrix units; elsewhere a plain loop.
//
// The encoding mirrors encoding_v2.py exactly: the board is flipped and the
// colours swapped when Black is to move, 12 piece planes (mine then
// theirs), 4 castling planes, 1 en passant plane.
#pragma once

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#elif defined(USE_SCIPY_OPENBLAS)
// numpy's bundled OpenBLAS (scipy-openblas, 64-bit integers, prefixed names)
extern "C" void scipy_cblas_sgemm64_(int order, int ta, int tb, int64_t m, int64_t n, int64_t k,
                                     float alpha, const float *a, int64_t lda, const float *b,
                                     int64_t ldb, float beta, float *c, int64_t ldc);
#elif defined(USE_CBLAS)
extern "C" {                       // the cluster's ATLAS header has no C++ guard
#include <cblas.h>                 // ATLAS / OpenBLAS on Linux (the cluster)
}
#endif

#include "chess.h"

namespace nn {

const int PLANES = 17, POLICY_PLANES = 73;

inline void gemm(int M, int N, int K, const float *A, const float *B, float *C) {
    // C (M x N) = A (M x K) * B (K x N), all row-major
#if defined(USE_SCIPY_OPENBLAS)
    scipy_cblas_sgemm64_(101, 111, 111, M, N, K, 1.0f, A, K, B, N, 0.0f, C, N);  // row-major, no transposes
#elif defined(__APPLE__) || defined(USE_CBLAS)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.0f,
                A, K, B, N, 0.0f, C, N);
#else
    for (int i = 0; i < M; ++i) {
        float *c = C + (size_t)i * N;
        for (int j = 0; j < N; ++j) c[j] = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = A[(size_t)i * K + k];
            const float *b = B + (size_t)k * N;
            for (int j = 0; j < N; ++j) c[j] += a * b[j];
        }
    }
#endif
}

struct Conv {
    int out = 0, in = 0, k = 1;     // k is 1 or 3
    std::vector<float> w, b;
};

struct Net {
    int blocks = 0, channels = 0;
    Conv stem, policy_conv, policy_out, value_conv;
    std::vector<Conv> conv1, conv2;
    std::vector<float> fc1_w, fc1_b, fc2_w, fc2_b;
    std::vector<int16_t> lookup;    // (64, 64, 6) -> policy index or -1

    // scratch, grown as needed
    std::vector<float> cols, a, b, c, pol, val;

    void load(const std::string &path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open weights " + path);
        char magic[4];
        f.read(magic, 4);
        if (std::memcmp(magic, "CTRS", 4)) throw std::runtime_error("not a CTRS weight file");
        int32_t hdr[3];
        f.read((char *)hdr, sizeof hdr);
        if (hdr[0] != 1) throw std::runtime_error("unknown weight file version");
        blocks = hdr[1]; channels = hdr[2];
        auto read = [&](std::vector<float> &v, size_t n) {
            v.resize(n);
            f.read((char *)v.data(), n * sizeof(float));
        };
        auto conv = [&](Conv &cv, int out, int in, int k) {
            cv.out = out; cv.in = in; cv.k = k;
            read(cv.w, (size_t)out * in * k * k);
            read(cv.b, out);
        };
        int C = channels;
        conv(stem, C, PLANES, 3);
        conv1.resize(blocks); conv2.resize(blocks);
        for (int i = 0; i < blocks; ++i) { conv(conv1[i], C, C, 3); conv(conv2[i], C, C, 3); }
        conv(policy_conv, C, C, 3);
        conv(policy_out, POLICY_PLANES, C, 1);
        conv(value_conv, 8, C, 1);
        read(fc1_w, 256 * 512); read(fc1_b, 256);
        read(fc2_w, 256); read(fc2_b, 1);
        lookup.resize(64 * 64 * 6);
        f.read((char *)lookup.data(), lookup.size() * sizeof(int16_t));
        if (!f) throw std::runtime_error("weight file is truncated");
    }

    long long macs() const {
        long long C = channels, sq = 64;
        return 17 * C * 9 * sq + blocks * 2 * C * C * 9 * sq + C * C * 9 * sq
               + C * 73 * sq + C * 8 * sq + 512 * 256 + 256;
    }

    // y = conv(x) + bias, optionally + residual, then optional ReLU.
    // x is [in][n*64], y is [out][n*64].
    void apply(const Conv &cv, const float *x, float *y, int n, bool relu,
               const float *residual = nullptr) {
        int N = n * 64;
        if (cv.k == 1) {
            gemm(cv.out, N, cv.in, cv.w.data(), x, y);
        } else {
            size_t K = (size_t)cv.in * 9;
            cols.resize(K * N);
            for (int ci = 0; ci < cv.in; ++ci)
                for (int ky = 0; ky < 3; ++ky)
                    for (int kx = 0; kx < 3; ++kx) {
                        float *row = cols.data() + ((size_t)ci * 9 + ky * 3 + kx) * N;
                        const float *src = x + (size_t)ci * N;
                        for (int p = 0; p < n; ++p)
                            for (int r = 0; r < 8; ++r) {
                                int rr = r + ky - 1;
                                for (int fl = 0; fl < 8; ++fl) {
                                    int ff = fl + kx - 1;
                                    row[p * 64 + r * 8 + fl] =
                                        (rr >= 0 && rr < 8 && ff >= 0 && ff < 8)
                                            ? src[p * 64 + rr * 8 + ff] : 0.0f;
                                }
                            }
                    }
            gemm(cv.out, N, (int)K, cv.w.data(), cols.data(), y);
        }
        for (int o = 0; o < cv.out; ++o) {
            float bias = cv.b[o];
            float *yo = y + (size_t)o * N;
            const float *ro = residual ? residual + (size_t)o * N : nullptr;
            for (int j = 0; j < N; ++j) {
                float v = yo[j] + bias + (ro ? ro[j] : 0.0f);
                yo[j] = relu && v < 0 ? 0.0f : v;
            }
        }
    }

    // The input planes for one position, written into x at column offset p.
    static void encode(const ch::Board &bd, float *x, int p, int n) {
        int N = n * 64;
        for (int pl = 0; pl < PLANES; ++pl) std::memset(x + (size_t)pl * N + p * 64, 0, 64 * sizeof(float));
        bool flip = bd.side == ch::BLACK;
        for (int s = 0; s < 64; ++s) {
            int pc = bd.sq[s];
            if (pc < 0) continue;
            int colour = pc / 6, type = pc % 6;
            int mine = (colour == bd.side) ? 0 : 6;
            int t = flip ? s ^ 56 : s;
            x[(size_t)(mine + type) * N + p * 64 + t] = 1.0f;
        }
        int rights = bd.castling;
        if (flip) rights = ((rights >> 2) & 3) | ((rights & 3) << 2);
        for (int bitn = 0; bitn < 4; ++bitn)
            if (rights >> bitn & 1)
                for (int s = 0; s < 64; ++s) x[(size_t)(12 + bitn) * N + p * 64 + s] = 1.0f;
        if (bd.ep != ch::NO_SQ) {
            int t = flip ? bd.ep ^ 56 : bd.ep;
            x[(size_t)16 * N + p * 64 + t] = 1.0f;
        }
    }

    // The trunk for n positions; leaves the stream in `a`.
    void trunk(const std::vector<const ch::Board *> &boards) {
        int n = (int)boards.size(), N = n * 64, C = channels;
        std::vector<float> x((size_t)PLANES * N);
        for (int p = 0; p < n; ++p) encode(*boards[p], x.data(), p, n);
        a.resize((size_t)C * N); b.resize((size_t)C * N); c.resize((size_t)C * N);
        apply(stem, x.data(), a.data(), n, true);
        for (int i = 0; i < blocks; ++i) {
            apply(conv1[i], a.data(), b.data(), n, true);
            apply(conv2[i], b.data(), c.data(), n, true, a.data());
            std::swap(a, c);
        }
    }

    // Value head on the stream in `a`: one number per position, -1..1.
    void value_head(int n, std::vector<float> &out) {
        int N = n * 64;
        val.resize((size_t)8 * N);
        apply(value_conv, a.data(), val.data(), n, true);
        out.resize(n);
        std::vector<float> flat(512), hidden(256);
        for (int p = 0; p < n; ++p) {
            for (int ch8 = 0; ch8 < 8; ++ch8)
                for (int s = 0; s < 64; ++s) flat[ch8 * 64 + s] = val[(size_t)ch8 * N + p * 64 + s];
            for (int h = 0; h < 256; ++h) {
                float sum = fc1_b[h];
                const float *w = fc1_w.data() + (size_t)h * 512;
                for (int i = 0; i < 512; ++i) sum += w[i] * flat[i];
                hidden[h] = sum > 0 ? sum : 0;
            }
            float v = fc2_b[0];
            for (int h = 0; h < 256; ++h) v += fc2_w[h] * hidden[h];
            out[p] = std::tanh(v);
        }
    }

    // Values only: trunk and value head, no policy head.
    void values(const std::vector<const ch::Board *> &boards, std::vector<float> &out) {
        if (boards.empty()) { out.clear(); return; }
        trunk(boards);
        value_head((int)boards.size(), out);
    }

    int policy_index(const ch::Board &bd, ch::Move m) const {
        int flip = bd.side == ch::BLACK ? 56 : 0;
        int from = m.from ^ flip, to = m.to ^ flip;
        // castling is looked up king-onto-rook, where the nets learned it
        // (encoding_v2.CASTLE_ONTO_ROOK)
        if (bd.castling && bd.sq[m.from] % 6 == ch::KING && from == 4 && (to == 6 || to == 2))
            to = to == 6 ? 7 : 0;
        return lookup[((from << 6) | to) * 6 + m.promo];
    }

    // Value and softmaxed priors over the given legal moves, one position.
    float evaluate(const ch::Board &bd, const std::vector<ch::Move> &moves,
                   std::vector<float> &priors) {
        std::vector<const ch::Board *> one{&bd};
        trunk(one);
        std::vector<float> v;
        value_head(1, v);
        pol.resize((size_t)channels * 64);
        apply(policy_conv, a.data(), pol.data(), 1, true);
        std::vector<float> logits((size_t)POLICY_PLANES * 64);
        apply(policy_out, pol.data(), logits.data(), 1, false);
        priors.resize(moves.size());
        float mx = -1e30f;
        for (size_t i = 0; i < moves.size(); ++i) {
            int idx = policy_index(bd, moves[i]);
            // policy output idx = square * 73 + plane; stored [plane][square]
            float l = idx >= 0 ? logits[(size_t)(idx % POLICY_PLANES) * 64 + idx / POLICY_PLANES] : -1e30f;
            priors[i] = l;
            if (l > mx) mx = l;
        }
        float sum = 0;
        for (float &p : priors) { p = std::exp(p - mx); sum += p; }
        for (float &p : priors) p /= sum;
        return v[0];
    }
};

}  // namespace nn
