// Where the frontier net's time goes, per position and per move, on one core.
//   cnnue_speed CNUE FENFILE
// For every position: feature lists for both views (lists), a full rebuild
// (refresh = lists + build), the forward pass; for every legal move: make,
// incremental update (lists + diff, or a rebuild on a bucket change), forward.
// Build: c++ -std=c++17 -O3 -march=x86-64-v3 -I../abengine cnnue_speed.cpp -o cnnue_speed
#include <chrono>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "chess.h"
#include "cnnue.h"

using clk = std::chrono::steady_clock;
static double ns(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::nano>(b - a).count(); }

int main(int argc, char **argv) {
    if (argc < 3) { std::fprintf(stderr, "cnnue_speed CNUE FENFILE\n"); return 1; }
    cnnue::Net net; net.load(argv[1]);
    std::vector<std::string> fens; std::ifstream in(argv[2]); std::string l;
    while (std::getline(in, l)) if (!l.empty()) fens.push_back(l);
    auto parent = std::make_unique<cnnue::Accumulator>(), child = std::make_unique<cnnue::Accumulator>();
    double t_lists = 0, t_refresh = 0, t_fwd = 0, t_update = 0, t_child_fwd = 0;
    long long n_pos = 0, n_moves = 0, rebuilds = 0, k_rows = 0, tp_rows = 0;
    volatile float sink = 0;
    for (int rep = 0; rep < 3; ++rep)
        for (auto &fen : fens) {
            ch::Board b; b.set_fen(fen);
            auto t0 = clk::now();
            for (int v = 0; v < 2; ++v) cnnue::lists(b, v, parent->view[v]);
            auto t1 = clk::now();
            cnnue::refresh(net, b, *parent);
            auto t2 = clk::now();
            sink = sink + cnnue::forward(net, *parent, b);
            auto t3 = clk::now();
            t_lists += ns(t0, t1); t_refresh += ns(t1, t2); t_fwd += ns(t2, t3); ++n_pos;
            std::vector<ch::Move> moves; b.legal_moves(moves);
            for (auto m : moves) {
                b.make(m);
                auto u0 = clk::now();
                cnnue::update(net, *parent, *child, b);
                auto u1 = clk::now();
                sink = sink + cnnue::forward(net, *child, b);
                auto u2 = clk::now();
                t_update += ns(u0, u1); t_child_fwd += ns(u1, u2); ++n_moves;
                for (int v = 0; v < 2; ++v) {
                    const auto &p = parent->view[v], &c = child->view[v];
                    if (c.key != p.key) { ++rebuilds; continue; }
                    // rows touched by the diff
                    int i = 0, j = 0;
                    while (i < p.nk || j < c.nk) {
                        if (j == c.nk || (i < p.nk && p.k[i] < c.k[j])) { ++k_rows; ++i; }
                        else if (i == p.nk || c.k[j] < p.k[i]) { ++k_rows; ++j; }
                        else { ++i; ++j; }
                    }
                    i = 0; j = 0;
                    while (i < p.ntp || j < c.ntp) {
                        if (j == c.ntp || (i < p.ntp && p.tp[i] < c.tp[j])) { ++tp_rows; ++i; }
                        else if (i == p.ntp || c.tp[j] < p.tp[i]) { ++tp_rows; ++j; }
                        else { ++i; ++j; }
                    }
                }
                b.unmake(m);
            }
        }
    std::printf("positions %lld, moves %lld\n", n_pos, n_moves);
    std::printf("per position: lists (2 views) %.0f ns, full refresh %.0f ns, forward %.0f ns\n",
                t_lists / n_pos, t_refresh / n_pos, t_fwd / n_pos);
    std::printf("per move: update %.0f ns (rebuilt views %.1f%%; per non-rebuilt view %.1f K rows, %.1f threat/pair rows), forward %.0f ns\n",
                t_update / n_moves, 100.0 * rebuilds / (2.0 * n_moves),
                double(k_rows) / std::max(1LL, 2 * n_moves - rebuilds), double(tp_rows) / std::max(1LL, 2 * n_moves - rebuilds),
                t_child_fwd / n_moves);
    std::printf("=> about %.0f evaluated nodes/s on one core from the net alone\n", 1e9 / ((t_update + t_child_fwd) / n_moves));
    return sink == 12345.0f;
}
