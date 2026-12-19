// nsearch.h - alpha-beta search around the NNUE evaluation.
//
// search.h orders moves by the CNN's policy head; an NNUE has no policy, so
// this search uses the classic machinery instead:
//
//   ordering   the transposition-table move, then captures and promotions
//              by most valuable victim / least valuable attacker, then the
//              two killer moves of this ply (quiet moves that caused a
//              cutoff in a sibling), then quiet moves by history score (how
//              often a from-to move caused cutoffs, aged as it goes)
//   pruning    in nodes off the principal variation, not in check:
//              reverse futility - static eval far above beta at low depth
//                  means the opponent will not let us get here; return
//              null move - pass, search shallower; if we still beat beta,
//                  a real move will too (skipped without pieces, where
//                  zugzwang makes passing a lie)
//              late move pruning - at low depth, quiet moves far down the
//                  list are not searched at all
//              futility - at low depth, quiet moves cannot lift a static
//                  eval this far below alpha
//   reductions late quiet moves are searched shallower (log depth x log
//              move number), less for PV nodes, killers and moves with good
//              history; re-searched at full depth if they beat alpha
//   extensions one ply for being in check
//   root       iterative deepening with aspiration windows from depth 5
//   leaves     quiescence: stand pat on the eval, then captures and
//              promotions (all evasions when in check), with delta pruning
//
// The accumulator is updated on every move and kept in a stack, one per ply,
// so unmaking a move costs nothing. The evaluation is a template parameter
// (an "Eval" policy below): SmallNet is the (768 -> H) x 2 net of nnue.h,
// Frontier the Stockfish-feature net of cnnue.h.
//
// Threads work as in search.h (Lazy SMP): one shared lock-free table, a
// board, accumulator stack, killers and history per thread.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <thread>

#include "chess.h"
#include "cnnue.h"
#include "nnue.h"
#include "search.h"

namespace nsrch {

using ch::Board;
using ch::Move;
using srch::Info;
using srch::Limits;
using srch::Shared;
using srch::TTData;

const int MATE = srch::MATE, INF = srch::INF, MAX_PLY = srch::MAX_PLY;

// Eval policies: the network, its accumulator, and the three operations the
// search needs. delta() is called before a move is made, update() after.
struct SmallNet {
    using Net = nnue::Net;
    using Acc = nnue::Accumulator;
    using Delta = nnue::Delta;
    static void refresh(const Net &n, const Board &b, Acc &a) { nnue::refresh(n, b, a); }
    static Delta delta(const Board &b, Move m) { return nnue::delta(b, m); }
    static void update(const Net &n, const Acc &p, Acc &c, const Delta &d, const Board &) { nnue::update(n, p, c, d); }
    static int evaluate(const Net &n, const Acc &a, const Board &b) { return nnue::evaluate(n, a, b.side); }
};

struct Frontier {
    using Net = cnnue::Net;
    using Acc = cnnue::Accumulator;
    struct Delta {};
    static void refresh(const Net &n, const Board &b, Acc &a) { cnnue::refresh(n, b, a); }
    static Delta delta(const Board &, Move) { return {}; }
    static void update(const Net &n, const Acc &p, Acc &c, const Delta &, const Board &after) { cnnue::update(n, p, c, after); }
    static int evaluate(const Net &n, const Acc &a, const Board &b) { return cnnue::evaluate(n, a, b); }
};
const int EVAL_LIMIT = 10000;                  // well clear of mate scores
const int VALUE[6] = {100, 320, 330, 500, 900, 0};
enum { EXACT = srch::EXACT, LOWER = srch::LOWER, UPPER = srch::UPPER };

struct Reductions {
    int r[64][64];
    Reductions() {
        for (int d = 0; d < 64; ++d)
            for (int m = 0; m < 64; ++m)
                r[d][m] = (d && m) ? int(0.75 + std::log(d) * std::log(m) / 2.25) : 0;
    }
};
inline const Reductions &LMR() { static Reductions t; return t; }

template <class E>
class Worker {
public:
    Worker(const typename E::Net &n, Shared &s, int id)
        : net(n), sh(s), id(id), acc(MAX_PLY + 2), moves(MAX_PLY + 2), scores(MAX_PLY + 2),
          quiets(MAX_PLY + 2) {
        for (auto &v : moves) v.reserve(256);
        for (auto &v : scores) v.reserve(256);
        for (auto &v : quiets) v.reserve(256);
        clear_history();
    }

    const typename E::Net &net;
    Shared &sh;
    int id;
    long long nodes = 0;
    bool aborted = false;
    Move best{};
    int best_score = 0, completed = 0, seldepth = 0;

    void clear_history() {
        std::memset(history, 0, sizeof history);
        std::memset(killers, 0, sizeof killers);
    }

    void run(const Board &root, const std::function<void(const Info &)> &report, bool main_thread) {
        b = root;
        aborted = false; nodes = 0; completed = 0;
        for (auto &h : history) for (auto &f : h) for (int &x : f) x /= 2;   // age, keep the gist
        std::memset(killers, 0, sizeof killers);
        E::refresh(net, b, acc[0]);

        std::vector<Move> legal;
        b.legal_moves(legal);
        if (legal.empty()) return;
        best = legal[0];
        int offset = (id > 0 && id % 2 == 1) ? 1 : 0;
        int prev = 0;
        for (int depth = 1 + offset; depth <= sh.limits.depth && depth < MAX_PLY - 4; ++depth) {
            seldepth = 0;
            int window = 20, alpha = -INF, beta = INF;
            if (depth >= 5) { alpha = prev - window; beta = prev + window; }
            int score;
            while (true) {
                root_best = Move{};
                score = negamax(depth, alpha, beta, 0, false);
                if (aborted) break;
                if (score <= alpha) {
                    beta = (alpha + beta) / 2;
                    alpha = std::max(-INF, score - window);
                } else if (score >= beta) {
                    beta = std::min(INF, score + window);
                    if (!root_best.null()) best = root_best;   // a fail high is still a better move
                } else break;
                window *= 2;
                if (window > 1000) { alpha = -INF; beta = INF; }
            }
            if (aborted) break;
            if (!root_best.null()) best = root_best;
            best_score = prev = score; completed = depth;
            if (main_thread && report) report(Info{depth, score, sh.nodes.load(), sh.elapsed(), pv(b)});
            if (std::abs(score) > MATE - MAX_PLY && depth > 8) break;
            if (main_thread && sh.elapsed() > sh.limits.seconds * 0.5) break;
        }
    }

    std::vector<Move> pv(Board &bd, int length = 16) {
        std::vector<Move> line, legal;
        for (int i = 0; i < length; ++i) {
            TTData e;
            if (!sh.tt.probe(bd.key, e) || !e.move) break;
            Move m = Move::unpack(e.move);
            bd.legal_moves(legal);
            if (std::find(legal.begin(), legal.end(), m) == legal.end()) break;
            line.push_back(m);
            bd.make(m);
            if (bd.repeated(2)) break;
        }
        for (int i = (int)line.size() - 1; i >= 0; --i) bd.unmake(line[i]);
        return line;
    }

private:
    Board b;
    std::vector<typename E::Acc> acc;
    std::vector<std::vector<Move>> moves;
    std::vector<std::vector<int>> scores;
    std::vector<std::vector<Move>> quiets;
    Move killers[MAX_PLY + 2][2];
    int history[2][64][64];
    Move root_best{};

    bool out_of_time() {
        if ((++nodes & 1023) == 0) {
            long long total = sh.nodes.fetch_add(1024) + 1024;
            if (sh.stop || sh.elapsed() > sh.limits.seconds
                || (sh.limits.nodes && total >= sh.limits.nodes))
                aborted = true;
        }
        return aborted || (aborted = sh.stop.load(std::memory_order_relaxed));
    }

    int eval(int ply) {
        int v = E::evaluate(net, acc[ply], b);
        return std::max(-EVAL_LIMIT, std::min(EVAL_LIMIT, v));
    }

    static int to_tt(int s, int ply) {
        return s > MATE - MAX_PLY ? s + ply : s < -MATE + MAX_PLY ? s - ply : s;
    }
    static int from_tt(int s, int ply) {
        return s > MATE - MAX_PLY ? s - ply : s < -MATE + MAX_PLY ? s + ply : s;
    }

    // Victim value first, attacker as tie-break; promotions as captures of
    // the promoted piece.
    int capture_score(Move m) const {
        int victim = b.sq[m.to] >= 0 ? VALUE[b.sq[m.to] % 6] : (b.is_capture(m) ? 100 : 0);
        if (m.promo) victim += VALUE[m.promo - 1] - 100;
        return victim * 16 - VALUE[b.sq[m.from] % 6] / 10;
    }

    void score_moves(int ply, Move tt_move) {
        auto &mv = moves[ply];
        auto &sc = scores[ply];
        sc.resize(mv.size());
        for (size_t i = 0; i < mv.size(); ++i) {
            Move m = mv[i];
            if (m == tt_move) sc[i] = 1 << 30;
            else if (b.is_capture(m) || m.promo) sc[i] = (1 << 28) + capture_score(m);
            else if (m == killers[ply][0]) sc[i] = (1 << 27) + 1;
            else if (m == killers[ply][1]) sc[i] = 1 << 27;
            else sc[i] = history[b.side][m.from][m.to];
        }
    }

    // Selection sort, one step at a time: most nodes cut off after a move
    // or two, so sorting the whole list would be wasted.
    Move pick(int ply, size_t i) {
        auto &mv = moves[ply];
        auto &sc = scores[ply];
        size_t best_i = i;
        for (size_t j = i + 1; j < mv.size(); ++j)
            if (sc[j] > sc[best_i]) best_i = j;
        std::swap(mv[i], mv[best_i]);
        std::swap(sc[i], sc[best_i]);
        return mv[i];
    }

    void reward(int ply, Move m, int depth) {
        if (killers[ply][0] != m) { killers[ply][1] = killers[ply][0]; killers[ply][0] = m; }
        int bonus = std::min(16 * depth * depth, 1600);
        auto bump = [&](Move q, int amount) {
            int &h = history[b.side][q.from][q.to];
            h += amount - h * std::abs(amount) / 16384;     // stays within +-16384
        };
        bump(m, bonus);
        for (Move q : quiets[ply])
            if (q != m) bump(q, -bonus);
    }

    // Makes m if it is legal and updates the accumulator for ply + 1.
    bool play(Move m, int ply) {
        auto d = E::delta(b, m);
        int us = b.side;
        b.make(m);
        if (b.attacked(b.king_sq(us), us ^ 1)) { b.unmake(m); return false; }
        E::update(net, acc[ply], acc[ply + 1], d, b);
        return true;
    }

    int qsearch(int alpha, int beta, int ply) {
        if (out_of_time()) return 0;
        seldepth = std::max(seldepth, ply);
        if (ply >= MAX_PLY - 1) return eval(ply);
        if (b.halfmove >= 100 || b.insufficient()) return 0;
        bool check = b.in_check();
        int best_v, stand = 0;
        auto &mv = moves[ply];
        mv.clear();
        if (check) {
            best_v = -INF;
            b.pseudo_moves(mv);
        } else {
            stand = best_v = eval(ply);
            if (best_v >= beta) return best_v;
            alpha = std::max(alpha, best_v);
            b.pseudo_moves(mv, true);
        }
        score_moves(ply, Move{});
        int legal = 0;
        for (size_t i = 0; i < mv.size(); ++i) {
            Move m = pick(ply, i);
            // Delta pruning: even winning this piece cannot reach alpha.
            if (!check && !m.promo) {
                int victim = b.sq[m.to] >= 0 ? VALUE[b.sq[m.to] % 6] : 100;
                if (stand + victim + 200 <= alpha) continue;
            }
            if (!play(m, ply)) continue;
            ++legal;
            int s = -qsearch(-beta, -alpha, ply + 1);
            b.unmake(m);
            if (aborted) return 0;
            if (s > best_v) {
                best_v = s;
                if (s > alpha) { alpha = s; if (alpha >= beta) break; }
            }
        }
        if (check && legal == 0) return -MATE + ply;
        return best_v;
    }

    int negamax(int depth, int alpha, int beta, int ply, bool after_null) {
        bool pv_node = beta - alpha > 1;
        bool root = ply == 0;
        if (out_of_time()) return 0;
        if (!root) {
            if (b.halfmove >= 100 || b.insufficient() || b.repeated(1)) return 0;
            if (ply >= MAX_PLY - 2) return eval(ply);
            // Mate distance: no line from here can beat a mate already found.
            alpha = std::max(alpha, -MATE + ply);
            beta = std::min(beta, MATE - ply - 1);
            if (alpha >= beta) return alpha;
        }
        bool check = b.in_check();
        if (check) ++depth;
        if (depth <= 0) return qsearch(alpha, beta, ply);
        seldepth = std::max(seldepth, ply);

        TTData e;
        bool have = sh.tt.probe(b.key, e);
        Move tt_move = have ? Move::unpack(e.move) : Move{};
        if (have && !pv_node && e.depth >= depth) {
            int s = from_tt(e.score, ply);
            if (e.flag == EXACT || (e.flag == LOWER && s >= beta) || (e.flag == UPPER && s <= alpha))
                return s;
        }

        int static_eval = check ? -INF : eval(ply);
        if (!pv_node && !check) {
            // Reverse futility pruning.
            if (depth <= 6 && static_eval - 80 * depth >= beta && std::abs(beta) < MATE - MAX_PLY)
                return static_eval;
            // Null move pruning.
            if (!after_null && depth >= 3 && static_eval >= beta && b.has_pieces(b.side)) {
                int r = 3 + depth / 4 + std::min((static_eval - beta) / 200, 3);
                b.make_null();
                acc[ply + 1] = acc[ply];
                int s = -negamax(depth - 1 - r, -beta, -beta + 1, ply + 1, true);
                b.unmake_null();
                if (aborted) return 0;
                if (s >= beta) return s >= MATE - MAX_PLY ? beta : s;
            }
        }

        auto &mv = moves[ply];
        mv.clear();
        b.pseudo_moves(mv);
        score_moves(ply, tt_move);
        quiets[ply].clear();

        int alpha0 = alpha, best_v = -INF, legal = 0;
        Move best_move{};
        for (size_t i = 0; i < mv.size(); ++i) {
            Move m = pick(ply, i);
            bool quiet = !b.is_capture(m) && !m.promo;
            if (!pv_node && !check && quiet && legal > 0 && best_v > -MATE + MAX_PLY) {
                if (depth <= 4 && (int)quiets[ply].size() >= 3 + depth * depth) continue;   // late move pruning
                if (depth <= 4 && static_eval + 100 + 90 * depth <= alpha) continue;        // futility
            }
            if (!play(m, ply)) continue;
            ++legal;
            if (quiet) quiets[ply].push_back(m);
            bool gives_check = b.in_check();
            int new_depth = depth - 1, s;
            if (legal == 1) {
                s = -negamax(new_depth, -beta, -alpha, ply + 1, false);
            } else {
                int r = 0;
                if (depth >= 3 && legal > (pv_node ? 3 : 2) && quiet && !gives_check) {
                    r = LMR().r[std::min(depth, 63)][std::min(legal, 63)];
                    if (pv_node) r -= 1;
                    if (m == killers[ply][0] || m == killers[ply][1]) r -= 1;
                    r -= history[b.side ^ 1][m.from][m.to] / 8192;   // the mover is the side that just moved
                    r = std::max(0, std::min(r, new_depth - 1));
                }
                s = -negamax(new_depth - r, -alpha - 1, -alpha, ply + 1, false);
                if (!aborted && r > 0 && s > alpha)
                    s = -negamax(new_depth, -alpha - 1, -alpha, ply + 1, false);
                if (!aborted && s > alpha && s < beta)
                    s = -negamax(new_depth, -beta, -alpha, ply + 1, false);
            }
            b.unmake(m);
            if (aborted) return 0;
            if (s > best_v) {
                best_v = s;
                best_move = m;
                if (s > alpha) {
                    alpha = s;
                    if (root) root_best = m;
                    if (alpha >= beta) {
                        if (quiet) reward(ply, m, depth);
                        break;
                    }
                }
            }
        }
        if (legal == 0) return check ? -MATE + ply : 0;
        int flag = best_v <= alpha0 ? UPPER : best_v >= beta ? LOWER : EXACT;
        sh.tt.store(b.key, to_tt(best_v, ply), depth, flag, best_move.pack());
        return best_v;
    }
};

// ---------------------------------------------------------------- front end

template <class E>
class Searcher {
public:
    const typename E::Net &net;
    int threads = 1;
    std::atomic<bool> stop{false};
    long long nodes = 0;
    int seldepth = 0;
    std::function<void(const Info &)> report;

    explicit Searcher(const typename E::Net &n, int tt_bits = 23) : net(n), shared(new Shared(tt_bits)) {}

    void clear() {
        shared->tt.clear();
        workers.clear();
    }

    Move search(Board &root, const Limits &lim, int *score_out = nullptr, int *depth_out = nullptr) {
        shared->start = std::chrono::steady_clock::now();
        shared->limits = lim;
        shared->stop = false;
        shared->nodes = 0;
        stop = false;
        ensure_workers();
        std::vector<std::thread> helpers;
        for (int i = 1; i < (int)workers.size(); ++i)
            helpers.emplace_back([this, i, &root]() { workers[i]->run(root, nullptr, false); });
        std::thread watcher([this]() {
            while (!shared->stop) {
                if (stop) shared->stop = true;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        });
        workers[0]->run(root, report, true);
        shared->stop = true;
        for (auto &t : helpers) t.join();
        watcher.join();

        Worker<E> *best = workers[0].get();
        for (auto &w : workers)
            if (w->completed > best->completed) best = w.get();
        nodes = 0;
        for (auto &w : workers) nodes += w->nodes;
        seldepth = best->seldepth;
        if (score_out) *score_out = best->best_score;
        if (depth_out) *depth_out = best->completed;
        return best->best;
    }

    std::vector<Move> pv(Board &b, int length = 16) {
        ensure_workers();
        return workers[0]->pv(b, length);
    }

    double elapsed() const { return shared->elapsed(); }

private:
    std::unique_ptr<Shared> shared;
    std::vector<std::unique_ptr<Worker<E>>> workers;

    void ensure_workers() {
        if ((int)workers.size() != std::max(1, threads)) {
            workers.clear();
            for (int i = 0; i < std::max(1, threads); ++i)
                workers.emplace_back(new Worker<E>(net, *shared, i));
        }
    }
};

}  // namespace nsrch
