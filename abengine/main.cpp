// main.cpp - Citrus alpha-beta engine: UCI, plus test and benchmark tools.
//
//   citrus_ab [--weights FILE]               UCI engine (the default)
//   citrus_ab play [--weights FILE] [--time S] [--black] [--fen "FEN"] [--threads N]
//                                            play it in the terminal
//   citrus_ab perft "FEN" DEPTH              move generator check
//   citrus_ab evalcheck WEIGHTS CHECKFILE    net vs PyTorch reference
//   citrus_ab bench WEIGHTS [SECONDS] [THREADS]  search speed on fixed positions
//   citrus_ab evalspeed WEIGHTS              raw network evaluations a second
//   citrus_ab nnuecheck NNUE CHECKFILE       NNUE vs Python, incremental vs refresh
//   citrus_ab nnuespeed NNUE                 NNUE update and evaluation speed
//   citrus_ab nbench NNUE [SECONDS] [THREADS] NNUE search depth and speed
//   citrus_ab ntactics NNUE [SECONDS]        NNUE search on known tactics
//   citrus_ab cfeat FENFILE                  frontier-net input features, in
//                                            nnue/featdump's format
//   citrus_ab ceval CNUE FENFILE             frontier-net evaluation of each FEN
//   citrus_ab ccheck CNUE [FENFILE]          frontier net: incremental vs refresh
//
// A weights file ending in .nnue (--weights, or Weights at startup) runs the
// NNUE engine, one ending in .cnue the frontier NNUE (cnnue.h: a bullet
// quantised.bin from nnue/train), anything else the CNN one. nbench and
// ntactics take either kind of NNUE.
//
// The weights come from export_net.py. Without --weights the engine looks
// for net.bin beside the executable.

#include <chrono>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <thread>

#include "chess.h"
#include "net.h"
#include "nnue.h"
#include "nsearch.h"
#include "search.h"

using namespace ch;

static std::string score_text(int s) {
    if (std::abs(s) > srch::MATE - srch::MAX_PLY) {
        int moves = (srch::MATE - std::abs(s) + 1) / 2;
        return "mate " + std::to_string(s > 0 ? moves : -moves);
    }
    return "cp " + std::to_string(s);
}

static void print_info(const srch::Info &i) {
    std::string line = "info depth " + std::to_string(i.depth) + " score " + score_text(i.score)
                       + " nodes " + std::to_string(i.nodes)
                       + " nps " + std::to_string((long long)(i.nodes / std::max(i.seconds, 1e-6)))
                       + " time " + std::to_string((long long)(i.seconds * 1000)) + " pv";
    for (Move m : i.pv) line += " " + move_uci(m);
    std::cout << line << std::endl;
}

static int cmd_perft(int argc, char **argv) {
    if (argc < 4) { std::cerr << "perft \"FEN\" DEPTH\n"; return 1; }
    Board b; b.set_fen(argv[2]);
    auto t = std::chrono::steady_clock::now();
    U64 n = perft(b, std::atoi(argv[3]));
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    std::printf("%llu nodes in %.2fs\n", (unsigned long long)n, s);
    return 0;
}

// Compares the C++ forward pass with PyTorch's on the positions export_net.py
// wrote out: the value, and the prior of every legal move.
static int cmd_evalcheck(int argc, char **argv) {
    if (argc < 4) { std::cerr << "evalcheck WEIGHTS CHECKFILE\n"; return 1; }
    nn::Net net; net.load(argv[2]);
    std::ifstream in(argv[3]);
    std::string line;
    int positions = 0, move_mismatch = 0;
    double worst_v = 0, worst_p = 0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        size_t a = line.find('|'), b2 = line.find('|', a + 1);
        std::string fen = line.substr(0, a);
        float ref_v = std::stof(line.substr(a + 1, b2 - a - 1));
        std::istringstream pairs(line.substr(b2 + 1));
        Board bd; bd.set_fen(fen);
        std::vector<Move> moves; bd.legal_moves(moves);
        std::vector<float> pri;
        float v = net.evaluate(bd, moves, pri);
        worst_v = std::max(worst_v, (double)std::fabs(v - ref_v));
        std::string tok;
        int seen = 0;
        while (pairs >> tok) {
            size_t c = tok.find(':');
            std::string mv = tok.substr(0, c);
            float ref_p = std::stof(tok.substr(c + 1));
            bool found = false;
            for (size_t i = 0; i < moves.size(); ++i)
                if (move_uci(moves[i]) == mv) {
                    worst_p = std::max(worst_p, (double)std::fabs(pri[i] - ref_p));
                    found = true;
                }
            if (!found) ++move_mismatch;
            ++seen;
        }
        if (seen != (int)moves.size()) ++move_mismatch;
        ++positions;
    }
    bool ok = worst_v < 1e-3 && worst_p < 1e-3 && move_mismatch == 0;
    std::printf("%d positions: worst value gap %.2e, worst prior gap %.2e, move list mismatches %d -> %s\n",
                positions, worst_v, worst_p, move_mismatch, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int cmd_evalspeed(int argc, char **argv) {
    if (argc < 3) { std::cerr << "evalspeed WEIGHTS\n"; return 1; }
    nn::Net net; net.load(argv[2]);
    Board b;
    b.set_fen("r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10");
    std::printf("net %dx%d, %.1fM multiply-adds a position\n", net.blocks, net.channels, net.macs() / 1e6);
    for (int batch : {1, 8, 32}) {
        std::vector<const Board *> boards(batch, &b);
        std::vector<float> v;
        net.values(boards, v);
        int reps = 0;
        auto t = std::chrono::steady_clock::now();
        double s = 0;
        while (s < 1.0) {
            net.values(boards, v); ++reps;
            s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        }
        std::printf("  values, batch %2d: %8.0f positions/s\n", batch, reps * batch / s);
    }
    std::vector<Move> moves; b.legal_moves(moves);
    std::vector<float> pri;
    int reps = 0;
    auto t = std::chrono::steady_clock::now();
    double s = 0;
    while (s < 1.0) {
        net.evaluate(b, moves, pri); ++reps;
        s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    }
    std::printf("  value + policy, one at a time: %8.0f positions/s\n", reps / s);
    return 0;
}

static std::string describe(const nn::Net &n) {
    return "net " + std::to_string(n.blocks) + "x" + std::to_string(n.channels);
}
static std::string describe(const nnue::Net &n) {
    return "NNUE (768 -> " + std::to_string(n.hidden) + ") x 2";
}
static std::string describe(const cnnue::Net &n) {
    return "frontier NNUE (K32H3 + threats + pawn pairs -> 1024 x 2 -> 8 stacks; " + n.a.text() + ")";
}
static bool ends_with(const std::string &path, const char *ext) {
    size_t n = std::strlen(ext);
    return path.size() > n && path.compare(path.size() - n, n, ext) == 0;
}
static bool is_nnue(const std::string &path) { return ends_with(path, ".nnue"); }
static bool is_cnue(const std::string &path) { return ends_with(path, ".cnue"); }

// ---------------------------------------------------------------- NNUE tests

static bool same_acc(const nnue::Net &net, const nnue::Accumulator &a, const nnue::Accumulator &b) {
    return std::memcmp(a.v[0], b.v[0], net.hidden * 2) == 0
        && std::memcmp(a.v[1], b.v[1], net.hidden * 2) == 0;
}

// Walks every line of a small perft tree, updating the accumulator move by
// move as a search would, and compares it with a full refresh at every node.
struct TreeCheck {
    const nnue::Net &net;
    std::vector<nnue::Accumulator> stack;
    long long nodes = 0, bad = 0;
    long long kinds[6] = {};     // quiet, capture, en passant, castling, promotion, promotion-capture
    explicit TreeCheck(const nnue::Net &n) : net(n), stack(64) {}

    void walk(Board &b, int depth, int ply) {
        if (depth == 0) return;
        std::vector<Move> moves;
        b.legal_moves(moves);
        nnue::Accumulator fresh;
        for (Move m : moves) {
            int pt = b.sq[m.from] % 6;
            bool cap = b.sq[m.to] >= 0;
            bool ep = pt == PAWN && m.to == b.ep && file_of(m.from) != file_of(m.to) && !cap;
            bool castle = pt == KING && (m.to - m.from == 2 || m.from - m.to == 2);
            ++kinds[m.promo ? (cap ? 5 : 4) : castle ? 3 : ep ? 2 : cap ? 1 : 0];
            nnue::update(net, stack[ply], stack[ply + 1], nnue::delta(b, m));
            b.make(m);
            nnue::refresh(net, b, fresh);
            ++nodes;
            if (!same_acc(net, stack[ply + 1], fresh)) {
                if (++bad <= 5) std::printf("  MISMATCH after %s in %s\n", move_uci(m).c_str(), "a perft tree");
            }
            walk(b, depth - 1, ply + 1);
            b.unmake(m);
        }
    }
};

// 1. The C++ evaluation against export_nnue.py's integer reference: must be
//    identical, position by position.
// 2. Incremental updates against full refreshes, through perft trees from
//    those positions and from positions chosen to contain castling, en
//    passant and promotions: must be identical at every node.
static int cmd_nnuecheck(int argc, char **argv) {
    if (argc < 4) { std::cerr << "nnuecheck NNUE CHECKFILE\n"; return 1; }
    nnue::Net net; net.load(argv[2]);
    std::ifstream in(argv[3]);
    std::string line;
    std::vector<std::string> fens;
    int positions = 0, wrong = 0;
    double float_gap = 0;
    nnue::Accumulator acc;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        size_t a = line.find('|'), b2 = line.find('|', a + 1);
        std::string fen = line.substr(0, a);
        int ref = std::stoi(line.substr(a + 1, b2 - a - 1));
        double ref_float = std::stod(line.substr(b2 + 1));
        Board bd; bd.set_fen(fen);
        nnue::refresh(net, bd, acc);
        int cp = nnue::evaluate(net, acc, bd.side);
        if (cp != ref && ++wrong <= 5)
            std::printf("  eval %d, reference %d: %s\n", cp, ref, fen.c_str());
        float_gap += std::fabs(cp - ref_float);
        fens.push_back(fen);
        ++positions;
    }
    std::printf("evaluation: %d positions, %d differ from the Python integer reference "
                "(mean %.2f cp from the float model)\n", positions, wrong, float_gap / std::max(1, positions));

    // Positions with every special move available near the root.
    const char *special[] = {
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",   // kiwipete
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",      // promotions
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",                             // en passant
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "4k3/1P6/8/2pP4/8/8/6p1/4K2R w K c6 0 1",
    };
    TreeCheck tc(net);
    auto run = [&](const std::string &fen, int depth) {
        Board bd; bd.set_fen(fen);
        nnue::refresh(net, bd, tc.stack[0]);
        tc.walk(bd, depth, 0);
    };
    for (const char *f : special) run(f, 4);
    for (size_t i = 0; i < fens.size() && i < 300; ++i) run(fens[i], 2);
    std::printf("incremental vs refresh: %lld nodes, %lld mismatches\n", tc.nodes, tc.bad);
    std::printf("  moves covered: quiet %lld, capture %lld, en passant %lld, castling %lld, "
                "promotion %lld, promotion-capture %lld\n",
                tc.kinds[0], tc.kinds[1], tc.kinds[2], tc.kinds[3], tc.kinds[4], tc.kinds[5]);
    bool covered = true;
    for (long long k : tc.kinds) covered &= k > 0;
    bool ok = wrong == 0 && tc.bad == 0 && covered;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// Raw speeds, and a perft that updates the accumulator on every move and
// evaluates every leaf - roughly what a search pays per node.
static long long nnue_perft(const nnue::Net &net, std::vector<nnue::Accumulator> &stack,
                            Board &b, int depth, int ply, long long &checksum) {
    std::vector<Move> moves;
    b.legal_moves(moves);
    long long n = 0;
    for (Move m : moves) {
        nnue::update(net, stack[ply], stack[ply + 1], nnue::delta(b, m));
        b.make(m);
        if (depth == 1) { checksum += nnue::evaluate(net, stack[ply + 1], b.side); ++n; }
        else n += nnue_perft(net, stack, b, depth - 1, ply + 1, checksum);
        b.unmake(m);
    }
    return n;
}

static int cmd_nnuespeed(int argc, char **argv) {
    if (argc < 3) { std::cerr << "nnuespeed NNUE\n"; return 1; }
    nnue::Net net; net.load(argv[2]);
    Board b;
    b.set_fen("r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10");
    std::printf("NNUE (768 -> %d) x 2 -> 1, K %d\n", net.hidden, net.K);
    auto timed = [](const char *what, auto fn) {
        long long reps = 0;
        auto t = std::chrono::steady_clock::now();
        double s = 0;
        while (s < 1.0) {
            for (int i = 0; i < 1000; ++i) fn();
            reps += 1000;
            s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        }
        std::printf("  %-34s %12.0f a second  (%.0f ns each)\n", what, reps / s, s / reps * 1e9);
    };
    nnue::Accumulator a, c;
    nnue::refresh(net, b, a);
    volatile int sink = 0;
    Move quiet = b.parse_uci("f3e5"), capture = b.parse_uci("c3d5");
    nnue::Delta dq = nnue::delta(b, quiet), dc = nnue::delta(b, capture);
    timed("full refresh", [&]() { nnue::refresh(net, b, c); });
    timed("incremental update, quiet move", [&]() { nnue::update(net, a, c, dq); });
    timed("incremental update, capture", [&]() { nnue::update(net, a, c, dc); });
    timed("evaluate (output layer)", [&]() { sink = sink + nnue::evaluate(net, a, b.side); });

    std::vector<nnue::Accumulator> stack(16);
    for (int with_net = 0; with_net < 2; ++with_net) {
        Board p; p.set_fen("r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10");
        nnue::refresh(net, p, stack[0]);
        long long checksum = 0;
        auto t = std::chrono::steady_clock::now();
        long long n = with_net ? nnue_perft(net, stack, p, 4, 0, checksum) : (long long)perft(p, 4);
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        std::printf("  perft 4 %-26s %12.0f nodes a second\n",
                    with_net ? "+ update + evaluate leaves" : "(move generation only)", n / s);
    }
    return 0;
}

// Search speed and depth on fixed positions, NNUE engine.
template <class E>
static int nbench_impl(int argc, char **argv) {
    typename E::Net net; net.load(argv[2]);
    double seconds = argc > 3 ? std::atof(argv[3]) : 2.0;
    int threads = argc > 4 ? std::atoi(argv[4]) : 1;
    const char *fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10",
        "8/5pk1/6p1/3R4/5P2/6P1/r5KP/8 w - - 0 40",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    };
    nsrch::Searcher<E> s(net);
    s.threads = threads;
    std::printf("%s, %.1fs a position, %d thread(s)\n", describe(net).c_str(), seconds, threads);
    long long total = 0; double time = 0;
    for (const char *fen : fens) {
        Board b; b.set_fen(fen);
        srch::Limits lim; lim.seconds = seconds;
        int score, depth;
        Move m = s.search(b, lim, &score, &depth);
        std::printf("  %-8s %-10s depth %2d (sel %2d)  %10lld nodes  %8.0f nodes/s   %s\n",
                    move_uci(m).c_str(), score_text(score).c_str(), depth, s.seldepth, s.nodes,
                    s.nodes / s.elapsed(), fen);
        total += s.nodes; time += s.elapsed();
        s.clear();
    }
    std::printf("overall %.0f nodes/s\n", total / time);
    return 0;
}

// A handful of well-known tactics (Win at Chess 1-10 and two mates): does
// the search find the move?
template <class E>
static int ntactics_impl(int argc, char **argv) {
    typename E::Net net; net.load(argv[2]);
    double seconds = argc > 3 ? std::atof(argv[3]) : 1.0;
    const char *tests[][2] = {
        {"r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "h5f7"},
        {"6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "d1d8"},
        {"2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1", "g3g6"},
        {"8/7p/5k2/5p2/p1p2P2/Pr1pPK2/1P1R3P/8 b - - 0 1", "b3b2"},
        {"5rk1/1ppb3p/p1pb4/6q1/3P1p1r/2P1R2P/PP1BQ1P1/5RKN w - - 0 1", "e3g3"},
        {"r1bq2rk/pp3pbp/2p1p1pQ/7P/3P4/2PB1N2/PP3PPR/2KR4 w - - 0 1", "h6h7"},
        {"5k2/6pp/p1qN4/1p1p4/3P4/2PKP2Q/PP3r2/3R4 b - - 0 1", "c6c4"},
        {"7k/p7/1R5K/6r1/6p1/6P1/8/8 w - - 0 1", "b6b7"},
        {"rnbqkb1r/pppp1ppp/8/4P3/6n1/7P/PPPNPPP1/R1BQKBNR b KQkq - 0 1", "g4e3"},
        {"r4q1k/p2bR1rp/2p2Q1N/5p2/5p2/2P5/PP3PPP/R5K1 w - - 0 1", "e7f7"},
        {"3q1rk1/p4pp1/2pb3p/3p4/6Pr/1PNQ4/P1PB1PP1/4RRK1 b - - 0 1", "d6h2"},
        {"2br2k1/2q3rn/p2NppQ1/2p1P3/Pp5R/4P3/1P3PPP/3R2K1 w - - 0 1", "h4h7"},
    };
    nsrch::Searcher<E> s(net);
    int found = 0, n = 0;
    for (auto &t : tests) {
        Board b; b.set_fen(t[0]);
        srch::Limits lim; lim.seconds = seconds;
        int score, depth;
        Move m = s.search(b, lim, &score, &depth);
        bool ok = move_uci(m) == t[1];
        found += ok; ++n;
        std::printf("  %s  played %-6s wanted %-6s %-10s depth %d\n", ok ? "ok  " : "MISS",
                    move_uci(m).c_str(), t[1], score_text(score).c_str(), depth);
        s.clear();
    }
    std::printf("%d of %d found in %.1fs each\n", found, n, seconds);
    return 0;
}

static int cmd_nbench(int argc, char **argv) {
    if (argc < 3) { std::cerr << "nbench NNUE|CNUE [SECONDS] [THREADS]\n"; return 1; }
    return is_cnue(argv[2]) ? nbench_impl<nsrch::Frontier>(argc, argv) : nbench_impl<nsrch::SmallNet>(argc, argv);
}
static int cmd_ntactics(int argc, char **argv) {
    if (argc < 3) { std::cerr << "ntactics NNUE|CNUE [SECONDS]\n"; return 1; }
    return is_cnue(argv[2]) ? ntactics_impl<nsrch::Frontier>(argc, argv) : ntactics_impl<nsrch::SmallNet>(argc, argv);
}

// ---------------------------------------------------------------- frontier NNUE tests

static std::vector<std::string> read_fens(const char *path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error(std::string("cannot open ") + path);
    std::vector<std::string> fens;
    std::string line;
    while (std::getline(in, line)) {
        size_t bar = line.find('|');
        if (bar != std::string::npos) line = line.substr(0, bar);
        while (!line.empty() && (line.back() == ' ' || line.back() == '\r')) line.pop_back();
        if (!line.empty()) fens.push_back(line);
    }
    return fens;
}

// Same lines as nnue/featdump --fen-file: "<n> <s|n> <K|T|P> idx ...", sorted.
static int cmd_cfeat(int argc, char **argv) {
    if (argc < 3) { std::cerr << "cfeat FENFILE\n"; return 1; }
    auto fens = read_fens(argv[2]);
    std::string out;
    for (size_t n = 0; n < fens.size(); ++n) {
        Board b; b.set_fen(fens[n]);
        for (int p = 0; p < 2; ++p) {
            int view = p == 0 ? b.side : b.side ^ 1;
            cnnue::Bbs bb; cnnue::view_bitboards(b, view, bb);
            uint32_t k[cnnue::K_MAX], tp[cnnue::TP_MAX];
            int nk = cnnue::k32h3(bb, k), ntp = cnnue::threats_and_pairs(bb, tp);
            char tag = p == 0 ? 's' : 'n';
            out += std::to_string(n) + ' ' + tag + " K";
            for (int i = 0; i < nk; ++i) out += ' ' + std::to_string(k[i]);
            out += '\n' + std::to_string(n) + ' ' + tag + " T";
            for (int i = 0; i < ntp; ++i) if (tp[i] < (uint32_t)cnnue::THREAT_INPUTS) out += ' ' + std::to_string(tp[i]);
            out += '\n' + std::to_string(n) + ' ' + tag + " P";
            for (int i = 0; i < ntp; ++i) if (tp[i] >= (uint32_t)cnnue::THREAT_INPUTS) out += ' ' + std::to_string(tp[i] - cnnue::THREAT_INPUTS);
            out += '\n';
        }
        if (out.size() > (1 << 22)) { std::fwrite(out.data(), 1, out.size(), stdout); out.clear(); }
    }
    std::fwrite(out.data(), 1, out.size(), stdout);
    return 0;
}

// "<raw output> <centipawns>" per FEN, from a fresh accumulator.
static int cmd_ceval(int argc, char **argv) {
    if (argc < 4) { std::cerr << "ceval CNUE FENFILE\n"; return 1; }
    cnnue::Net net; net.load(argv[2]);
    auto acc = std::make_unique<cnnue::Accumulator>();
    for (auto &fen : read_fens(argv[3])) {
        Board b; b.set_fen(fen);
        cnnue::refresh(net, b, *acc);
        float g[64];
        float raw = cnnue::forward(net, *acc, b, g);
        std::printf("%.6f %d", raw, cnnue::evaluate(net, *acc, b));
        if (net.a.experts > 1)
            for (int x = 0; x < net.a.experts; ++x) std::printf(" %.4f", g[x]);
        std::printf("\n");
    }
    return 0;
}

static bool same_view(const cnnue::View &a, const cnnue::View &b) {
    return a.key == b.key && a.nk == b.nk && a.ntp == b.ntp
        && std::memcmp(a.v, b.v, sizeof a.v) == 0
        && std::memcmp(a.k, b.k, a.nk * sizeof(uint32_t)) == 0
        && std::memcmp(a.tp, b.tp, a.ntp * sizeof(uint32_t)) == 0;
}

// Incremental updates against full refreshes at every node of perft trees,
// as for nnuecheck; also counts how often a view had to be rebuilt.
static int cmd_ccheck(int argc, char **argv) {
    if (argc < 3) { std::cerr << "ccheck CNUE [FENFILE]\n"; return 1; }
    cnnue::Net net; net.load(argv[2]);
    std::vector<std::string> fens;
    if (argc > 3) fens = read_fens(argv[3]);
    std::vector<cnnue::Accumulator> stack(16);
    auto fresh = std::make_unique<cnnue::Accumulator>();
    long long nodes = 0, bad = 0, rebuilt = 0, kinds[6] = {};
    std::function<void(Board &, int, int)> walk = [&](Board &b, int depth, int ply) {
        if (depth == 0) return;
        std::vector<Move> moves;
        b.legal_moves(moves);
        for (Move m : moves) {
            int pt = b.sq[m.from] % 6;
            bool cap = b.sq[m.to] >= 0;
            bool ep = pt == PAWN && m.to == b.ep && file_of(m.from) != file_of(m.to) && !cap;
            bool castle = pt == KING && (m.to - m.from == 2 || m.from - m.to == 2);
            ++kinds[m.promo ? (cap ? 5 : 4) : castle ? 3 : ep ? 2 : cap ? 1 : 0];
            b.make(m);
            cnnue::update(net, stack[ply], stack[ply + 1], b);
            for (int v = 0; v < 2; ++v) rebuilt += stack[ply + 1].view[v].key != stack[ply].view[v].key;
            cnnue::refresh(net, b, *fresh);
            ++nodes;
            for (int v = 0; v < 2; ++v)
                if (!same_view(stack[ply + 1].view[v], fresh->view[v]) && ++bad <= 5)
                    std::printf("  MISMATCH (view %d) after %s\n", v, move_uci(m).c_str());
            walk(b, depth - 1, ply + 1);
            b.unmake(m);
        }
    };
    const char *special[] = {
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "4k3/1P6/8/2pP4/8/8/6p1/4K2R w K c6 0 1",
    };
    auto run = [&](const std::string &fen, int depth) {
        Board b; b.set_fen(fen);
        cnnue::refresh(net, b, stack[0]);
        walk(b, depth, 0);
    };
    for (const char *f : special) run(f, 3);
    for (size_t i = 0; i < fens.size() && i < 500; ++i) run(fens[i], 2);
    std::printf("incremental vs refresh: %lld nodes, %lld mismatches, %lld view rebuilds (%.1f%%)\n",
                nodes, bad, rebuilt, 50.0 * rebuilt / std::max(1LL, nodes));
    std::printf("  moves covered: quiet %lld, capture %lld, en passant %lld, castling %lld, "
                "promotion %lld, promotion-capture %lld\n",
                kinds[0], kinds[1], kinds[2], kinds[3], kinds[4], kinds[5]);
    bool covered = true;
    for (long long k : kinds) covered &= k > 0;
    bool ok = bad == 0 && covered;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int cmd_bench(int argc, char **argv) {
    if (argc < 3) { std::cerr << "bench WEIGHTS [SECONDS]\n"; return 1; }
    nn::Net net; net.load(argv[2]);
    double seconds = argc > 3 ? std::atof(argv[3]) : 5.0;
    int threads = argc > 4 ? std::atoi(argv[4]) : 1;
    const char *fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10",
        "8/5pk1/6p1/3R4/5P2/6P1/r5KP/8 w - - 0 40",
    };
    srch::Searcher s(net);
    s.threads = threads;
    s.report = print_info;
    std::printf("%d thread(s)\n", threads);
    long long total = 0; double time = 0;
    for (const char *fen : fens) {
        Board b; b.set_fen(fen);
        std::cout << fen << std::endl;
        srch::Limits lim; lim.seconds = seconds;
        int score, depth;
        Move m = s.search(b, lim, &score, &depth);
        std::printf("  -> %s  depth %d, %lld nodes, %lld net calls for %lld positions\n\n",
                    move_uci(m).c_str(), depth, s.nodes, s.net_calls, s.net_positions);
        total += s.nodes; time += s.elapsed();
        s.clear();
    }
    std::printf("overall %.0f nodes/s\n", total / time);
    return 0;
}


// ---------------------------------------------------------------- play

// Standard algebraic notation for a legal move: piece letter, enough of the
// origin square to be unambiguous, x for captures, promotion, + or #.
static std::string san(Board &b, Move m) {
    std::string out;
    int pt = b.sq[m.from] % 6;
    if (pt == KING && (m.to - m.from == 2 || m.from - m.to == 2))
        out = m.to > m.from ? "O-O" : "O-O-O";
    else {
        bool cap = b.is_capture(m);
        if (pt == PAWN) {
            if (cap) out += char('a' + file_of(m.from));
        } else {
            out += "PNBRQK"[pt];
            std::vector<Move> legal; b.legal_moves(legal);
            bool same_file = false, same_rank = false, other = false;
            for (Move o : legal)
                if (o != m && o.to == m.to && b.sq[o.from] == b.sq[m.from]) {
                    other = true;
                    if (file_of(o.from) == file_of(m.from)) same_file = true;
                    if (rank_of(o.from) == rank_of(m.from)) same_rank = true;
                }
            if (other) {
                if (!same_file) out += char('a' + file_of(m.from));
                else if (!same_rank) out += char('1' + rank_of(m.from));
                else out += sq_name(m.from);
            }
        }
        if (cap) out += 'x';
        out += sq_name(m.to);
        if (m.promo) { out += '='; out += "??NBRQ"[m.promo]; }
    }
    b.make(m);
    if (b.in_check()) {
        std::vector<Move> replies; b.legal_moves(replies);
        out += replies.empty() ? '#' : '+';
    }
    b.unmake(m);
    return out;
}

static void show(const Board &b) {
    const char *glyph = "PNBRQKpnbrqk";
    for (int r = 7; r >= 0; --r) {
        std::printf("  %d  ", r + 1);
        for (int f = 0; f < 8; ++f) {
            int p = b.sq[r * 8 + f];
            std::printf("%c ", p < 0 ? '.' : glyph[p]);
        }
        std::printf("\n");
    }
    std::printf("\n     a b c d e f g h\n\n");
}

static Move parse_any(Board &b, std::string text) {
    while (!text.empty() && (text.back() == '+' || text.back() == '#' || text.back() == '!'
                             || text.back() == '?')) text.pop_back();
    std::vector<Move> legal; b.legal_moves(legal);
    for (Move m : legal) {
        std::string s = san(b, m);
        while (!s.empty() && (s.back() == '+' || s.back() == '#')) s.pop_back();
        if (s == text || move_uci(m) == text) return m;
        if (text == "0-0" && s == "O-O") return m;
        if (text == "0-0-0" && s == "O-O-O") return m;
    }
    return Move{};
}

template <class NetT, class SearcherT>
static int cmd_play(int argc, char **argv, const std::string &weights) {
    double seconds = 3.0;
    int threads = 1;
    bool human_white = true;
    std::string fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--time" && i + 1 < argc) seconds = std::atof(argv[++i]);
        else if (a == "--black") human_white = false;
        else if (a == "--fen" && i + 1 < argc) fen = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
    }
    NetT net; net.load(weights);
    SearcherT searcher(net);
    searcher.threads = std::max(1, threads);
    Board b; b.set_fen(fen);
    std::printf("Citrus AB, %s (%s), %.1fs a move. You are %s.\n",
                describe(net).c_str(), weights.c_str(), seconds, human_white ? "White" : "Black");
    std::printf("Moves as e4, Nf3, O-O or e2e4. Commands: board, undo, quit.\n\n");
    std::vector<Move> played;
    show(b);
    while (true) {
        std::vector<Move> legal; b.legal_moves(legal);
        if (legal.empty()) {
            std::printf("%s\n", b.in_check() ? (b.side == WHITE ? "Checkmate - Black wins." : "Checkmate - White wins.")
                                             : "Stalemate - draw.");
            break;
        }
        if (b.halfmove >= 100 || b.insufficient() || b.repeated(2)) {
            std::printf("Draw.\n");
            break;
        }
        if ((b.side == WHITE) == human_white) {
            std::printf("your move: ");
            std::fflush(stdout);
            std::string text;
            if (!std::getline(std::cin, text) || text == "quit") break;
            if (text == "board") { show(b); continue; }
            if (text == "undo") {
                for (int k = 0; k < 2 && !played.empty(); ++k) { b.unmake(played.back()); played.pop_back(); }
                show(b);
                continue;
            }
            Move m = parse_any(b, text);
            if (m.null()) { std::printf("not a legal move\n"); continue; }
            b.make(m); played.push_back(m);
        } else {
            srch::Limits lim; lim.seconds = seconds;
            int score = 0, depth = 0;
            Move m = searcher.search(b, lim, &score, &depth);
            std::string s = san(b, m);
            std::printf("\nCitrus plays %s   (%s, depth %d, %lld nodes, %.1fs)\n\n",
                        s.c_str(), score_text(score).c_str(), depth, searcher.nodes, searcher.elapsed());
            b.make(m); played.push_back(m);
            show(b);
        }
    }
    return 0;
}

static std::string exe_dir(const char *argv0) {
    std::string p(argv0);
    size_t slash = p.find_last_of('/');
    return slash == std::string::npos ? "." : p.substr(0, slash);
}

template <class NetT, class SearcherT>
static int uci(const std::string &weights_path, const char *engine_name) {
    NetT net;
    std::string loaded;
    std::string weights = weights_path;
    SearcherT searcher(net);
    auto ensure_net = [&](const std::string &path) {
        if (loaded == path) return;
        net.load(path);
        loaded = path;
        searcher.clear();             // threads take fresh copies of the new net
    };
    searcher.report = print_info;
    Board board;
    std::thread worker;
    auto finish = [&]() {
        if (worker.joinable()) { searcher.stop = true; worker.join(); }
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string cmd; in >> cmd;
        if (cmd == "uci") {
            std::cout << "id name " << engine_name << "\nid author Jimmy Zeng\n"
                      << "option name Weights type string default " << weights << "\n"
                      << "option name Threads type spin default 1 min 1 max 64\n"
                      << "uciok" << std::endl;
        } else if (cmd == "isready") {
            try { ensure_net(weights); }
            catch (std::exception &e) { std::cout << "info string " << e.what() << std::endl; }
            std::cout << "readyok" << std::endl;
        } else if (cmd == "setoption") {
            std::string tok, name, value; bool in_value = false;
            while (in >> tok) {
                if (tok == "name") continue;
                if (tok == "value") { in_value = true; continue; }
                (in_value ? value : name) += (in_value && !value.empty()) || (!in_value && !name.empty()) ? " " + tok : tok;
            }
            if (name == "Weights" && !value.empty()) weights = value;
            if (name == "Threads" && !value.empty()) {
                searcher.threads = std::max(1, std::min(64, std::atoi(value.c_str())));
            }
        } else if (cmd == "ucinewgame") {
            finish();
            searcher.clear();
        } else if (cmd == "position") {
            finish();
            std::string tok; in >> tok;
            if (tok == "startpos") {
                board.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
                in >> tok;
            } else if (tok == "fen") {
                std::string fen, part;
                while (in >> part && part != "moves") fen += (fen.empty() ? "" : " ") + part;
                board.set_fen(fen);
                tok = part;
            }
            if (tok == "moves") {
                std::string mv;
                while (in >> mv) {
                    Move m = board.parse_uci(mv);
                    if (m.null()) break;
                    board.make(m);
                }
            }
        } else if (cmd == "go") {
            finish();
            try { ensure_net(weights); }
            catch (std::exception &e) { std::cout << "info string " << e.what() << std::endl; continue; }
            long long wtime = -1, btime = -1, winc = 0, binc = 0, movetime = -1, nodes = 0;
            int depth = 64, movestogo = 0; bool infinite = false;
            std::string tok;
            while (in >> tok) {
                if (tok == "wtime") in >> wtime;
                else if (tok == "btime") in >> btime;
                else if (tok == "winc") in >> winc;
                else if (tok == "binc") in >> binc;
                else if (tok == "movetime") in >> movetime;
                else if (tok == "depth") in >> depth;
                else if (tok == "nodes") in >> nodes;
                else if (tok == "movestogo") in >> movestogo;
                else if (tok == "infinite") infinite = true;
            }
            srch::Limits lim;
            lim.depth = depth; lim.nodes = nodes;
            long long mine = board.side == WHITE ? wtime : btime;
            long long inc = board.side == WHITE ? winc : binc;
            if (infinite) lim.seconds = 1e9;
            else if (movetime > 0) lim.seconds = std::max(0.01, movetime / 1000.0 - 0.05);
            else if (mine >= 0) {
                double budget = mine / double(movestogo > 0 ? movestogo + 1 : 30) + inc * 0.8;
                budget = std::min(budget, mine * 0.3);
                lim.seconds = std::max(0.02, (budget - 60) / 1000.0);
            } else if (depth < 64 || nodes) lim.seconds = 1e9;
            searcher.stop = false;
            worker = std::thread([&searcher, &board, lim]() {
                Board copy = board;
                int score, d;
                Move m = searcher.search(copy, lim, &score, &d);
                if (m.null()) std::cout << "bestmove 0000" << std::endl;
                else std::cout << "bestmove " << move_uci(m) << std::endl;
            });
        } else if (cmd == "stop") {
            finish();
        } else if (cmd == "quit") {
            finish();
            break;
        }
    }
    finish();
    return 0;
}

int main(int argc, char **argv) {
    std::ios::sync_with_stdio(false);
    if (argc > 1) {
        std::string c = argv[1];
        try {
            if (c == "perft") return cmd_perft(argc, argv);
            if (c == "evalcheck") return cmd_evalcheck(argc, argv);
            if (c == "evalspeed") return cmd_evalspeed(argc, argv);
            if (c == "bench") return cmd_bench(argc, argv);
            if (c == "nnuecheck") return cmd_nnuecheck(argc, argv);
            if (c == "nnuespeed") return cmd_nnuespeed(argc, argv);
            if (c == "nbench") return cmd_nbench(argc, argv);
            if (c == "ntactics") return cmd_ntactics(argc, argv);
            if (c == "cfeat") return cmd_cfeat(argc, argv);
            if (c == "ceval") return cmd_ceval(argc, argv);
            if (c == "ccheck") return cmd_ccheck(argc, argv);
        } catch (std::exception &e) {
            std::cerr << e.what() << "\n";
            return 1;
        }
    }
    std::string weights = exe_dir(argv[0]) + "/net.bin";
    for (int i = 1; i + 1 < argc; ++i)
        if (std::string(argv[i]) == "--weights") weights = argv[i + 1];
    if (argc > 1 && std::string(argv[1]) == "play") {
        try {
            if (is_cnue(weights)) return cmd_play<cnnue::Net, nsrch::Searcher<nsrch::Frontier>>(argc, argv, weights);
            return is_nnue(weights) ? cmd_play<nnue::Net, nsrch::Searcher<nsrch::SmallNet>>(argc, argv, weights)
                                    : cmd_play<nn::Net, srch::Searcher>(argc, argv, weights);
        }
        catch (std::exception &e) { std::cerr << e.what() << "\n"; return 1; }
    }
    // The kind of engine follows the weights file given at startup: a .nnue
    // file runs the NNUE search, anything else the CNN one.
    if (is_cnue(weights)) return uci<cnnue::Net, nsrch::Searcher<nsrch::Frontier>>(weights, "Citrus Frontier");
    return is_nnue(weights) ? uci<nnue::Net, nsrch::Searcher<nsrch::SmallNet>>(weights, "Citrus NNUE")
                            : uci<nn::Net, srch::Searcher>(weights, "Citrus AB");
}
