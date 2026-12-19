// search.h - alpha-beta search with a neural evaluation.
//
// The same design as ab_search.py, compiled:
//   value head  static evaluation in centipawns, 400 * atanh(v), from the
//               side to move's view (the encoding is canonical, so negamax
//               needs no flipping)
//   policy head move ordering after the transposition-table move, and late
//               move reductions for low-prior quiet moves late in the list
// around iterative deepening, principal-variation search, a transposition
// table, check extensions and a capture search at the leaves.
//
// Threads (Lazy SMP, the scheme Stockfish uses): every thread searches the
// same root independently and they share one transposition table, so each
// thread's results steer and cut the others' trees. Each thread has its own
// copy of the net (the forward pass keeps scratch buffers) and its own
// evaluation caches, so nothing but the table is shared. The table is
// lock-free: an entry stores key XOR data next to the data, so a read that
// races a write fails the key check and is ignored instead of trusted.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <thread>
#include <unordered_map>

#include "chess.h"
#include "net.h"

namespace srch {

using ch::Board;
using ch::Move;

const int MATE = 32000, INF = 1000000, MAX_PLY = 96, QDEPTH = 8, CP_CLAMP = 3000;
const int PIECE_CP[6] = {100, 320, 330, 500, 900, 0};

// Asking the net about all children or captures in one batch, before
// knowing which the search will visit. In Python that paid for itself, since
// each call carried a large fixed cost; here batching gains little (10k ->
// 12.6k evaluations a second for 2x64 on one M4 core) and the positions the
// search never visits are pure waste - 21.7k evaluations for 12.4k nodes in
// the first benchmark. Off unless a net is so large that batching matters.
const bool PREFETCH = false;

enum { EXACT, LOWER, UPPER };

struct PolicyEntry {
    std::vector<Move> moves;     // best prior first
    std::vector<float> priors;
};

inline int to_cp(float v) {
    double x = std::max(-0.9999, std::min(0.9999, (double)v));
    int cp = (int)std::lround(400.0 * std::atanh(x));
    return std::max(-CP_CLAMP, std::min(CP_CLAMP, cp));
}

struct Limits {
    double seconds = 5.0;          // time for this move
    int depth = 64;
    long long nodes = 0;           // 0 = no node limit
};

struct Info {
    int depth; int score; long long nodes; double seconds; std::vector<Move> pv;
};

// ---------------------------------------------------------------- table

struct TTData { int score; int depth; int flag; uint16_t move; };

class Table {
public:
    explicit Table(int bits) : size(size_t(1) << bits), slots(new Slot[size_t(1) << bits]) { clear(); }

    void clear() {
        for (size_t i = 0; i < size; ++i) {
            slots[i].keyx.store(0, std::memory_order_relaxed);
            slots[i].data.store(0, std::memory_order_relaxed);
        }
    }
    bool probe(uint64_t key, TTData &out) const {
        const Slot &s = slots[key & (size - 1)];
        uint64_t d = s.data.load(std::memory_order_relaxed);
        uint64_t kx = s.keyx.load(std::memory_order_relaxed);
        if ((kx ^ d) != key || d == 0) return false;
        out.move = uint16_t(d & 0xFFFF);
        out.score = int16_t((d >> 16) & 0xFFFF);
        out.depth = int((d >> 32) & 0xFF);
        out.flag = int((d >> 40) & 0x3);
        return true;
    }
    void store(uint64_t key, int score, int depth, int flag, uint16_t move) {
        uint64_t d = uint64_t(move) | (uint64_t(uint16_t(int16_t(score))) << 16)
                     | (uint64_t(std::min(depth, 255)) << 32) | (uint64_t(flag) << 40)
                     | (uint64_t(1) << 48);     // never zero, so empty slots read as empty
        Slot &s = slots[key & (size - 1)];
        s.data.store(d, std::memory_order_relaxed);
        s.keyx.store(key ^ d, std::memory_order_relaxed);
    }

private:
    struct Slot { std::atomic<uint64_t> keyx{0}, data{0}; };
    size_t size;
    std::unique_ptr<Slot[]> slots;
};

// ---------------------------------------------------------------- shared state

struct Shared {
    Table tt;
    std::atomic<bool> stop{false};
    std::atomic<long long> nodes{0};
    std::chrono::steady_clock::time_point start;
    Limits limits;
    explicit Shared(int bits) : tt(bits) {}
    double elapsed() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
};

// ---------------------------------------------------------------- one thread

class Worker {
public:
    Worker(const nn::Net &n, Shared &s, int id) : net(n), sh(s), id(id) {}

    nn::Net net;                                   // own copy: own scratch buffers
    Shared &sh;
    int id;
    std::unordered_map<uint64_t, int16_t> value_cache;
    std::unordered_map<uint64_t, PolicyEntry> policy_cache;
    long long nodes = 0, net_calls = 0, net_positions = 0;
    bool aborted = false;
    // result of the last completed iteration
    Move best{}; int best_score = 0, completed = 0;

    void reset_caches_if_big() {
        if (value_cache.size() > 2000000) value_cache.clear();
        if (policy_cache.size() > 400000) policy_cache.clear();
    }

    PolicyEntry &policy(Board &b) {
        auto it = policy_cache.find(b.key);
        if (it != policy_cache.end()) return it->second;
        PolicyEntry e;
        std::vector<Move> moves;
        b.legal_moves(moves);
        if (!moves.empty()) {
            std::vector<float> pri;
            float v = net.evaluate(b, moves, pri);
            ++net_calls; ++net_positions;
            value_cache[b.key] = (int16_t)to_cp(v);
            std::vector<int> order(moves.size());
            for (size_t i = 0; i < order.size(); ++i) order[i] = (int)i;
            std::sort(order.begin(), order.end(), [&](int x, int y) { return pri[x] > pri[y]; });
            for (int i : order) { e.moves.push_back(moves[i]); e.priors.push_back(pri[i]); }
        }
        return policy_cache[b.key] = std::move(e);
    }

    // Iterative deepening for this thread. Helpers (id > 0) with an odd id
    // look one ply deeper each iteration, so the threads spread over depths.
    void run(Board root, const std::function<void(const Info &)> &report, bool main_thread) {
        aborted = false; nodes = net_calls = net_positions = 0; completed = 0;
        reset_caches_if_big();
        PolicyEntry &rootp = policy(root);
        if (rootp.moves.empty()) return;
        best = rootp.moves[0];
        int offset = (id > 0 && id % 2 == 1) ? 1 : 0;
        for (int depth = 1 + offset; depth <= sh.limits.depth; ++depth) {
            int score = negamax(root, depth, -INF, INF, 0);
            if (aborted) break;
            TTData e;
            if (sh.tt.probe(root.key, e) && e.move) best = Move::unpack(e.move);
            best_score = score; completed = depth;
            if (main_thread && report) report(Info{depth, score, sh.nodes.load(), sh.elapsed(), pv(root)});
            if (std::abs(score) > MATE - MAX_PLY) break;
            // starting another iteration that cannot finish is wasted time
            if (main_thread && sh.elapsed() > sh.limits.seconds * 0.55) break;
        }
    }

    std::vector<Move> pv(Board &b, int length = 12) {
        std::vector<Move> line, legal;
        for (int i = 0; i < length; ++i) {
            TTData e;
            if (!sh.tt.probe(b.key, e) || !e.move) break;
            Move m = Move::unpack(e.move);
            b.legal_moves(legal);
            if (std::find(legal.begin(), legal.end(), m) == legal.end()) break;
            line.push_back(m);
            b.make(m);
        }
        for (int i = (int)line.size() - 1; i >= 0; --i) b.unmake(line[i]);
        return line;
    }

private:
    bool out_of_time() {
        if ((nodes & 255) == 0) {
            long long total = sh.nodes.fetch_add(256) + 256;
            if (sh.stop || sh.elapsed() > sh.limits.seconds
                || (sh.limits.nodes && total >= sh.limits.nodes))
                aborted = true;
        }
        if (sh.stop) aborted = true;
        return aborted;
    }

    int value(const Board &b) {
        auto it = value_cache.find(b.key);
        if (it != value_cache.end()) return it->second;
        std::vector<const Board *> one{&b};
        std::vector<float> v;
        net.values(one, v);
        ++net_calls; ++net_positions;
        int cp = to_cp(v[0]);
        value_cache[b.key] = (int16_t)cp;
        return cp;
    }

    void prefetch(std::vector<Board> &children) {
        std::vector<const Board *> need;
        for (Board &c : children)
            if (!value_cache.count(c.key)) need.push_back(&c);
        if (need.empty()) return;
        std::vector<float> v;
        net.values(need, v);
        ++net_calls; net_positions += (long long)need.size();
        for (size_t i = 0; i < need.size(); ++i) value_cache[need[i]->key] = (int16_t)to_cp(v[i]);
    }

    bool draw(const Board &b, int ply) {
        return ply > 0 && (b.halfmove >= 100 || b.insufficient() || b.repeated(1));
    }
    static int to_tt(int s, int ply) {
        return s > MATE - MAX_PLY ? s + ply : s < -MATE + MAX_PLY ? s - ply : s;
    }
    static int from_tt(int s, int ply) {
        return s > MATE - MAX_PLY ? s - ply : s < -MATE + MAX_PLY ? s + ply : s;
    }

    std::vector<Board> copies_after(Board &b, const std::vector<Move> &moves) {
        std::vector<Board> out;
        out.reserve(moves.size());
        for (Move m : moves) {
            b.make(m);
            out.push_back(b);
            out.back().history.clear();
            out.back().undos.clear();
            b.unmake(m);
        }
        return out;
    }

    int qsearch(Board &b, int alpha, int beta, int ply, int qdepth) {
        ++nodes;
        if (out_of_time()) return 0;
        if (draw(b, ply)) return 0;
        bool check = b.in_check();
        std::vector<Move> moves;
        int best_v;
        if (check) {
            b.legal_moves(moves);
            if (moves.empty()) return -MATE + ply;
            if (qdepth <= -4 || ply >= MAX_PLY) return value(b);
            best_v = -INF;
        } else {
            best_v = value(b);
            if (best_v >= beta || qdepth <= 0 || ply >= MAX_PLY) return best_v;
            alpha = std::max(alpha, best_v);
            b.legal_moves(moves, true);          // captures and promotions
            if (moves.empty()) return best_v;
            auto victim = [&](Move m) {
                int p = b.sq[m.to];
                int v = p >= 0 ? PIECE_CP[p % 6] : (b.is_capture(m) ? 100 : 0);
                return v * 16 + m.promo * 100 - PIECE_CP[b.sq[m.from] % 6] / 10;
            };
            std::sort(moves.begin(), moves.end(), [&](Move x, Move y) { return victim(x) > victim(y); });
            if (PREFETCH && moves.size() > 1) {
                auto kids = copies_after(b, moves);
                prefetch(kids);
            }
        }
        for (Move m : moves) {
            b.make(m);
            int s = -qsearch(b, -beta, -alpha, ply + 1, qdepth - 1);
            b.unmake(m);
            if (aborted) return 0;
            if (s > best_v) {
                best_v = s;
                if (s > alpha) { alpha = s; if (alpha >= beta) break; }
            }
        }
        return best_v;
    }

    int negamax(Board &b, int depth, int alpha, int beta, int ply) {
        ++nodes;
        if (out_of_time()) return 0;
        if (draw(b, ply)) return 0;
        bool check = b.in_check();
        if (check) ++depth;
        if (depth <= 0) return qsearch(b, alpha, beta, ply, QDEPTH);

        int alpha0 = alpha;
        TTData e;
        bool have = sh.tt.probe(b.key, e);
        Move tt_move{};
        if (have) {
            tt_move = Move::unpack(e.move);
            if (e.depth >= depth && ply > 0) {
                int s = from_tt(e.score, ply);
                if (e.flag == EXACT) return s;
                if (e.flag == LOWER && s >= beta) return s;
                if (e.flag == UPPER && s <= alpha) return s;
            }
        }

        PolicyEntry &pe = policy(b);
        if (pe.moves.empty()) return check ? -MATE + ply : 0;
        std::vector<Move> moves = pe.moves;
        std::vector<float> priors = pe.priors;
        if (have && e.move) {
            auto it = std::find(moves.begin(), moves.end(), tt_move);
            if (it != moves.end()) {
                size_t i = it - moves.begin();
                std::rotate(moves.begin(), moves.begin() + i, moves.begin() + i + 1);
                std::rotate(priors.begin(), priors.begin() + i, priors.begin() + i + 1);
            }
        }

        if (PREFETCH && depth == 1) {
            auto kids = copies_after(b, moves);
            prefetch(kids);
        }

        int best_v = -INF;
        Move best_move = moves[0];
        for (size_t i = 0; i < moves.size(); ++i) {
            Move m = moves[i];
            bool quiet = !b.is_capture(m) && !m.promo;
            b.make(m);
            bool gives_check = b.in_check();
            bool reduce = depth >= 3 && i >= 3 && quiet && !check && !gives_check && priors[i] < 0.05f;
            int s;
            if (i == 0) {
                s = -negamax(b, depth - 1, -beta, -alpha, ply + 1);
            } else {
                s = -negamax(b, reduce ? depth - 2 : depth - 1, -alpha - 1, -alpha, ply + 1);
                if (!aborted && ((s > alpha && s < beta) || (reduce && s > alpha)))
                    s = -negamax(b, depth - 1, -beta, -alpha, ply + 1);
            }
            b.unmake(m);
            if (aborted) return 0;
            if (s > best_v) {
                best_v = s; best_move = m;
                if (s > alpha) { alpha = s; if (alpha >= beta) break; }
            }
        }

        int flag = best_v <= alpha0 ? UPPER : best_v >= beta ? LOWER : EXACT;
        sh.tt.store(b.key, to_tt(best_v, ply), depth, flag, best_move.pack());
        return best_v;
    }
};

// ---------------------------------------------------------------- front end

class Searcher {
public:
    nn::Net &net;
    int threads = 1;
    std::atomic<bool> stop{false};
    long long nodes = 0, net_calls = 0, net_positions = 0;
    std::function<void(const Info &)> report;

    explicit Searcher(nn::Net &n, int tt_bits = 22) : net(n), shared(new Shared(tt_bits)) {}

    void clear() {
        shared->tt.clear();
        workers.clear();                           // fresh caches
    }

    Move search(Board &root, const Limits &lim, int *score_out = nullptr, int *depth_out = nullptr) {
        shared->start = std::chrono::steady_clock::now();
        shared->limits = lim;
        shared->stop = false;
        shared->nodes = 0;
        stop = false;
        ensure_workers();

        // the main thread watches the external stop flag for UCI "stop"
        std::vector<std::thread> helpers;
        for (int i = 1; i < (int)workers.size(); ++i)
            helpers.emplace_back([this, i, root]() { workers[i]->run(root, nullptr, false); });
        std::thread watcher([this]() {
            while (!shared->stop) {
                if (stop) shared->stop = true;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        });
        workers[0]->run(root, report, true);
        shared->stop = true;
        for (auto &t : helpers) t.join();
        watcher.join();

        // the deepest completed iteration wins; ties go to the main thread
        Worker *best = workers[0].get();
        for (auto &w : workers)
            if (w->completed > best->completed) best = w.get();
        nodes = net_calls = net_positions = 0;
        for (auto &w : workers) { nodes += w->nodes; net_calls += w->net_calls; net_positions += w->net_positions; }
        if (score_out) *score_out = best->best_score;
        if (depth_out) *depth_out = best->completed;
        return best->best;
    }

    std::vector<Move> pv(Board &b, int length = 12) {
        ensure_workers();
        return workers[0]->pv(b, length);
    }

    double elapsed() const { return shared->elapsed(); }

private:
    std::unique_ptr<Shared> shared;
    std::vector<std::unique_ptr<Worker>> workers;

    void ensure_workers() {
        if ((int)workers.size() != std::max(1, threads)) {
            workers.clear();
            for (int i = 0; i < std::max(1, threads); ++i)
                workers.emplace_back(new Worker(net, *shared, i));
        }
    }
};

}  // namespace srch
