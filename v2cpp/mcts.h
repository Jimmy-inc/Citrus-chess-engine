// mcts.h - search_v2.run_search, line for line.
//
// Batched PUCT with virtual loss, the position cache, draws only once they
// happen, and every default setting of the Python engine. The arithmetic is
// kept in the same order with the same types (Python floats are doubles;
// priors are float32 values, as Python receives them), so for a fixed
// number of simulations the tree comes out identical to the Python one.
//
// Not ported: quiescence and material blending (both off by default in
// search_v2.py) and Syzygy probing (left out for now - positions with five
// or fewer pieces can differ from the Python engine until it is added).
// CLAIM_DRAWS is not ported either; the default rule is.
//
// One addition the Python engine does not have (Nov 7): an MCTS-solver
// (Winands, Björnsson & Saito 2008; Lc0's "certainty propagation"), on by
// default (Settings::solver, UCI option Solver). A checkmated leaf is a
// proven loss for the side to move there; a node is a proven win once any
// child is a proven loss (for the opponent, who moves there), and a proven
// loss once every child is a proven win. Each proof carries its distance to
// mate in plies. Selection reads a proven child as exactly +1/-1 and stops
// at a proven node instead of searching below it; the root plays the
// fastest proven mate (or, lost, the slowest), and the search ends as soon
// as the root is a proven win. Why: once every move "wins", the value head
// rates them all near +1 and the most-visited move need not make progress;
// on Nov 6 the engine shuffled K+2B+2N against a bare king into a draw.
// Without a proof anywhere the tree is exactly the Python one, and `tree`
// (what v2cpp_check.py runs) keeps the solver off.
#pragma once

#include <chrono>
#include <cmath>
#include <deque>
#include <limits>
#include <unordered_map>
#include <unordered_set>

#include "board.h"
#include "net.h"

namespace v2 {

const double C_PUCT = 2.5;
const double DRAW_CONTEMPT = 0.0;
const int DEFAULT_SIMS = 800;
const int DEFAULT_BATCH = 48;
const int MIN_SIMS_BEFORE_DEADLINE = 32;
const double VIRTUAL_LOSS = 1.0;
const size_t CACHE_SIZE = 200000;         // run(): search_v2's size
// run_lanes: ten times that. At ~10,000-19,000 simulations a second 200,000
// positions are 10-20 s of search, after which a long think (or a ponder)
// pays the network again for transpositions it has already evaluated. An
// entry is ~450 bytes, so this is up to ~0.9 GB. The CacheSize option
// (Settings::cache_size) sets either.
const size_t LANE_CACHE_SIZE = 2000000;

inline double now() {
    return std::chrono::duration<double>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

// 32 bytes, two to a cache line (the fields are ordered widest first so no
// space is lost to alignment; a position has at most 218 legal moves).
struct Node {
    double visits = 0.0;          // becomes fractional-typed in Python too
    double total = 0.0;
    float prior = 0.0f;           // a Python float made from float32
    int first = -1;               // children are nodes[first .. first + count)
    int16_t count = 0;
    int16_t mate = 0;             // with proven: plies to mate
    int8_t proven = 0;            // solver: +1 forced win, -1 forced loss, for the side to move here
    uint8_t pending = 0;          // run_lanes: this leaf is at a lane, waiting for its evaluation

    bool has_children() const { return count > 0; }   // "while node.children"
    double value() const { return visits != 0.0 ? total / visits : 0.0; }
};
static_assert(sizeof(Node) == 32, "Node layout");

struct KeyHash {
    size_t operator()(const Board::Key &k) const {
        uint64_t h = 1469598103934665603ULL;
        for (uint64_t v : k.bb) { h ^= v; h *= 1099511628211ULL; }
        h ^= (uint64_t)(uint8_t)k.castling | ((uint64_t)(uint8_t)k.side << 8) | ((uint64_t)(uint8_t)k.ep << 16);
        h *= 1099511628211ULL;
        return (size_t)h;
    }
};

struct CacheEntry {
    std::vector<Move> moves;
    std::vector<float> priors;    // array("f") in Python
    double value;
};

// search_v2's module-level cache: insertion-ordered, the oldest tenth
// dropped when it fills, kept across searches until the owner changes.
struct Cache {
    std::unordered_map<Board::Key, CacheEntry, KeyHash> map;
    std::deque<Board::Key> order;
    std::string owner;
    size_t capacity = CACHE_SIZE;
    void claim(const std::string &o, size_t cap = CACHE_SIZE) {
        if (owner != o) { map.clear(); order.clear(); owner = o; }
        capacity = std::max<size_t>(cap, 10);
    }
    const CacheEntry *get(const Board::Key &k) const {
        auto it = map.find(k);
        return it == map.end() ? nullptr : &it->second;
    }
    void remember(const Board::Key &k, const std::vector<Move> &moves,
                  const std::vector<float> &priors, double value) {
        if (map.size() >= capacity) {
            for (size_t i = 0; i < capacity / 10 && !order.empty(); ++i) {
                map.erase(order.front());
                order.pop_front();
            }
        }
        if (map.emplace(k, CacheEntry{moves, priors, value}).second) order.push_back(k);
    }
    void clear() { map.clear(); order.clear(); }
};

struct SearchLimit {
    std::atomic<double> deadline{0.0};     // 0 = none
    std::atomic<bool> stopped{false};
};

struct Settings {
    double contempt = DRAW_CONTEMPT, c_puct = C_PUCT, smoothing = 0.0;
    int batch = DEFAULT_BATCH, forced_depth = 0;
    bool fpu_on = false; double fpu = 0.0;
    bool solver = true;
    int lane_batch = 0;            // run_lanes: a torch lane's batch size (0: as the lane was started)
    size_t cache_size = 0;         // positions the cache holds (0: CACHE_SIZE, or LANE_CACHE_SIZE in run_lanes)
};

struct Tree {
    std::vector<Node> nodes;
    std::vector<Move> moves;      // moves[i] led to nodes[i]
    int root = 0;
    Node &operator[](int i) { return nodes[i]; }
};

inline Cache &global_cache() { static Cache c; return c; }

class Search {
public:
    Net &net;
    Settings s;
    explicit Search(Net &n) : net(n) {}

    // run_search: returns the tree; tree.nodes[tree.root] is the root.
    Tree run(Board root_board_in, long long sims, double deadline = 0.0,
             SearchLimit *limit = nullptr, int min_sims = MIN_SIMS_BEFORE_DEADLINE) {
        Tree t;
        t.nodes.reserve(1 << 16);
        t.nodes.push_back(Node{});
        t.moves.push_back(Move{});
        Cache &cache = global_cache();
        // use_cache: CACHE_SIZE > 0 and no quiescence (not ported, always off)
        cache.claim(net.path + "|" + net.backend + "|" + std::to_string(s.smoothing) + "|syzygy-off|castle-onto-rook",
                    s.cache_size ? s.cache_size : CACHE_SIZE);

        // root_board.copy(stack=root_board.halfmove_clock)
        Board root_board = root_board_in;
        if ((int)root_board.history.size() > root_board.halfmove)
            root_board.history.erase(root_board.history.begin(),
                                     root_board.history.end() - root_board.halfmove);
        root_board.undos.clear();

        std::vector<Move> root_moves;
        root_board.legal_moves_py(root_moves);
        std::vector<Move> kept; std::vector<int> idx;
        policy_indices(root_board, root_moves, kept, idx);
        std::vector<std::vector<float>> pri; std::vector<double> val;
        net.evaluate({&root_board}, {idx}, s.smoothing, pri, val);
        expand(t, 0, kept, pri[0]);

        long long done = 0;
        while (done < sims) {
            if (t[t.root].proven > 0) break;     // a forced mate is found: nothing left to decide
            double tnow = (deadline != 0.0 || (limit && limit->deadline.load() != 0.0)) ? now() : 0.0;
            if (deadline != 0.0 && done >= min_sims && tnow >= deadline) break;
            if (limit) {
                if (limit->stopped) break;
                double d = limit->deadline.load();
                if (d != 0.0 && done >= min_sims && tnow >= d) break;
            }
            long long want = std::min<long long>(s.batch, sims - done);
            struct Pending {
                int node; Board board; std::vector<int> path;
                std::vector<Move> moves; std::vector<int> indices;
                Board::Key key; bool hit;
                std::vector<float> hit_priors; double hit_value;
            };
            std::vector<Pending> pending;
            std::unordered_set<int> seen;
            long long attempts = 0;

            while ((long long)pending.size() < want && attempts < want * 3) {
                ++attempts;
                int node = t.root;
                std::vector<int> path{node};
                std::vector<Move> line;
                int depth = 0;
                while (t[node].has_children() && t[node].proven == 0) {
                    int picked = -1;
                    if (depth < s.forced_depth) picked = select_unvisited(t, node);
                    if (picked < 0) picked = s.fpu_on ? select_child_fpu(t, node) : select_child(t, node);
                    line.push_back(t.moves[picked]);
                    path.push_back(picked);
                    node = picked;
                    ++depth;
                }
                if (t[node].proven != 0) {       // known result: back it up, nothing to search
                    backup(t, path, (double)t[node].proven);
                    ++done;
                    continue;
                }
                add_virtual_loss(t, path);
                if (seen.count(node)) { remove_virtual_loss(t, path); continue; }

                Board board = root_board;
                for (Move m : line) board.make(m);

                Board::Key key = board.cache_key();
                const CacheEntry *hit = cache.get(key);
                bool has_value = false;
                double value = 0.0;
                std::vector<Move> moves;
                if (hit) {
                    if (board.halfmove >= 100 || board.is_repetition(3)) { has_value = true; value = -s.contempt; }
                } else {
                    board.legal_moves_py(moves);
                    // leaf_terminal
                    if (moves.empty()) {
                        has_value = true; value = board.in_check() ? -1.0 : -s.contempt;
                        if (s.solver && value == -1.0) { t[node].proven = -1; t[node].mate = 0; }
                    }
                    else if (board.is_insufficient_material() || board.halfmove >= 100 || board.is_repetition(3)) {
                        has_value = true; value = -s.contempt;
                    }
                    // (Syzygy probe would go here)
                }
                if (has_value) {
                    remove_virtual_loss(t, path);
                    backup(t, path, value);
                    if (s.solver && t[node].proven != 0) propagate(t, path);
                    ++done;
                    continue;
                }
                seen.insert(node);
                // A hit is copied, as Python keeps its tuple alive even if
                // the cache evicts the entry before this batch is expanded.
                Pending p{node, board, path, {}, {}, key, hit != nullptr, {}, 0.0};
                if (hit) { p.moves = hit->moves; p.hit_priors = hit->priors; p.hit_value = hit->value; }
                else policy_indices(board, moves, p.moves, p.indices);
                pending.push_back(std::move(p));
            }

            if (pending.empty()) {
                if (attempts >= want * 3) break;
                continue;
            }

            // Positions not already known go to the network once each.
            std::vector<int> todo;                       // pending indices, first per key
            std::unordered_map<Board::Key, int, KeyHash> first;
            for (int i = 0; i < (int)pending.size(); ++i)
                if (!pending[i].hit && first.emplace(pending[i].key, i).second) todo.push_back(i);
            std::unordered_map<Board::Key, std::pair<std::vector<float>, double>, KeyHash> fresh;
            if (!todo.empty()) {
                std::vector<const Board *> boards; std::vector<std::vector<int>> rows;
                for (int i : todo) { boards.push_back(&pending[i].board); rows.push_back(pending[i].indices); }
                std::vector<std::vector<float>> priors; std::vector<double> values;
                net.evaluate(boards, rows, s.smoothing, priors, values);
                for (size_t k = 0; k < todo.size(); ++k) {
                    Pending &e = pending[todo[k]];
                    fresh[e.key] = {priors[k], values[k]};
                    cache.remember(e.key, e.moves, priors[k], values[k]);
                }
            }
            for (auto &e : pending) {
                const std::vector<float> *pr; double v;
                if (e.hit) { pr = &e.hit_priors; v = e.hit_value; }
                else { auto &f = fresh[e.key]; pr = &f.first; v = f.second; }
                expand(t, e.node, e.moves, *pr);
                remove_virtual_loss(t, e.path);
                backup(t, e.path, v);
                ++done;
            }
        }
        return t;
    }

    // ------------------------------------------------------------ lanes
    //
    // The same search fed to several processors at once (Net's lanes: the
    // Neural Engine, the GPU, the CPU cores). run() above collects a batch,
    // waits for the network, and applies the answers; here the tree keeps
    // working while batches are out. Whenever a lane is free it is given the
    // next batch of leaves, and each batch is applied the moment it lands -
    // also in the middle of collecting the next one, so every selection sees
    // the newest results.
    //
    // What is the same as run(): selection (PUCT, virtual loss on every leaf
    // that is out), the terminal rules, the solver, the cache, the first
    // visit to every root move. What differs:
    //   * A leaf found in the cache costs no network call, so it is expanded
    //     and backed up on the spot instead of holding a place in the batch.
    //     Batches are then always full of positions that need the network,
    //     and the fixed-size Core ML models run without padding.
    //   * A leaf that is already out (the same node, reached again) ends the
    //     batch at once: run() retries it up to 3 x batch times, but nothing
    //     has changed between tries, so every retry finds the same leaf.
    //   * A position that is out under another node (a transposition) waits
    //     for that evaluation instead of being sent twice, across batches as
    //     well as within one.
    //   * With more than one lane the order in which batches land depends on
    //     timing, so two runs of the same search can differ slightly. One
    //     lane ("lanes:ane:48") is deterministic.
    // More leaves are out at any moment than run()'s 48 (the lanes' batches
    // added together), which costs a little search quality per simulation
    // and buys about 1.6x the simulations.
    struct Flight {                       // one batch out at a lane
        EvalJob job;
        std::vector<Move> moves;          // every position's moves, laid out as job.idx
        struct Leaf {
            int node, slot;               // slot: which of the job's positions it is
            int path_at, path_len;        // its path from the root: paths[path_at .. path_at + path_len)
            Board::Key key;
            bool owner;                   // false: a transposition waiting on the owner's slot
        };
        std::vector<Leaf> leaves;
        std::vector<int> paths;           // every leaf's path, end to end
        void clear() { job.reset(); moves.clear(); leaves.clear(); paths.clear(); }
        void add_leaf(int node, int slot, const std::vector<int> &path, const Board::Key &key, bool owner) {
            leaves.push_back({node, slot, (int)paths.size(), (int)path.size(), key, owner});
            paths.insert(paths.end(), path.begin(), path.end());
        }
    };

    struct LaneStats {                    // the last run_lanes, for reports
        long long sims = 0, batches = 0, sent = 0, cache_hits = 0, shared = 0;
        double fill_seconds = 0.0, land_seconds = 0.0;   // collecting batches; applying results
    } stats;

    // `seed`: a tree already grown for this very position (subtree() of the
    // last search's tree) to carry on from; it is taken over, and `sims`
    // more simulations are added to it.
    Tree run_lanes(Board root_board_in, long long sims, double deadline = 0.0,
                   SearchLimit *limit = nullptr, int min_sims = MIN_SIMS_BEFORE_DEADLINE,
                   Tree *seed = nullptr) {
        if (!net.parallel()) return run(root_board_in, sims, deadline, limit, min_sims);
        prefer_fast_cores();
        stats = LaneStats{};
        Tree t;
        bool seeded = seed && !seed->nodes.empty() && seed->root == 0 && seed->nodes[0].has_children();
        if (seeded) {
            t = std::move(*seed);
        } else {
            t.nodes.push_back(Node{});
            t.moves.push_back(Move{});
        }
        // Room for the whole search in one piece: the memory is only used as
        // the tree grows into it, and the tree never has to be copied to a
        // bigger block in the middle of a search (~36 nodes a simulation).
        {
            size_t room = t.nodes.size() + (size_t)std::min<long long>(sims, 1500000) * 40 + 4096;
            t.nodes.reserve(room);
            t.moves.reserve(room);
        }
        Cache &cache = global_cache();
        cache.claim(net.path + "|" + net.backend + "|" + std::to_string(s.smoothing) + "|syzygy-off|castle-onto-rook",
                    s.cache_size ? s.cache_size : LANE_CACHE_SIZE);

        Board root_board = root_board_in;
        if ((int)root_board.history.size() > root_board.halfmove)
            root_board.history.erase(root_board.history.begin(),
                                     root_board.history.end() - root_board.halfmove);
        root_board.undos.clear();

        const int PLANES = 17 * 64;
        // Core ML lanes have the batch size of their models; a libtorch lane
        // takes any, so the Batch option (lane_batch) can set it.
        auto batch_of = [&](int lane) {
            const Lane &l = *net.lanes[lane];
            return l.kind == "torch" && s.lane_batch > 0 ? std::min(s.lane_batch, 512) : l.batch;
        };
        std::vector<Flight> flights(net.lanes.size());
        for (size_t i = 0; i < flights.size(); ++i)
            flights[i].job.planes.resize((size_t)batch_of((int)i) * PLANES);
        std::unordered_map<Board::Key, std::pair<int, int>, KeyHash> in_air;   // key -> (flight, slot)
        long long done = 0, flying = 0;     // simulations finished; leaves out at a lane
        std::vector<EvalJob *> fin;

        auto add_position = [&](Flight &f, const Board &board, const std::vector<Move> &moves) {
            int slot = f.job.n++;
            encode_float(board, f.job.planes.data() + (size_t)slot * PLANES);
            policy_indices_append(board, moves, f.moves, f.job.idx);
            f.job.offs.push_back((int)f.job.idx.size());
            return slot;
        };
        // Take a batch back without its answers: a failed call, or a batch
        // still being collected when time ran out.
        auto cancel = [&](Flight &f) {
            for (auto &l : f.leaves) {
                t[l.node].pending = 0;
                remove_virtual_loss(t, f.paths.data() + l.path_at, l.path_len);
                if (l.owner) in_air.erase(l.key);
            }
            flying -= (long long)f.leaves.size();
            f.leaves.clear();
            f.paths.clear();
        };
        auto apply = [&](Flight &f) {
            if (f.job.failed) {
                cancel(f);
                if (net.ready_lanes() == 0)
                    throw std::runtime_error("the network failed on every lane (" + net.lane_spec + ")");
                return;
            }
            for (auto &l : f.leaves) {
                int at = f.job.offs[l.slot], n = f.job.offs[l.slot + 1] - at;
                const float *pr = f.job.priors.data() + at;
                const Move *mv = f.moves.data() + at;
                double v = (double)f.job.values[l.slot];
                const int *path = f.paths.data() + l.path_at;
                expand(t, l.node, mv, pr, (size_t)n);
                t[l.node].pending = 0;
                remove_virtual_loss(t, path, l.path_len);
                backup(t, path, l.path_len, v);
                if (l.owner) {
                    cache.remember(l.key, std::vector<Move>(mv, mv + n), std::vector<float>(pr, pr + n), v);
                    in_air.erase(l.key);
                }
            }
            done += (long long)f.leaves.size();
            flying -= (long long)f.leaves.size();
            f.leaves.clear();
            f.paths.clear();
        };
        auto land = [&](bool block, int seen = 0) {
            net.collect(fin, block, seen);
            if (fin.empty()) return;
            double t0 = now();
            for (EvalJob *j : fin) apply(flights[j->lane]);
            stats.land_seconds += now() - t0;
        };
        auto time_up = [&]() {
            if (limit) {
                if (limit->stopped) return true;
                double d = limit->deadline.load();
                if (d != 0.0 && done >= min_sims && now() >= d) return true;
            }
            return deadline != 0.0 && done >= min_sims && now() >= deadline;
        };

        // The root: from the cache, or one position sent to the first lane.
        if (!seeded) {
            std::vector<Move> root_moves;
            root_board.legal_moves_py(root_moves);
            // Nothing to search (mate or stalemate on the board): the callers
            // check for this first. Above all it must not reach the cache,
            // where every other search would read it as an ordinary position.
            if (root_moves.empty()) return t;
            Board::Key key = root_board.cache_key();
            if (const CacheEntry *hit = cache.get(key)) {
                expand(t, 0, hit->moves.data(), hit->priors.data(), hit->moves.size());
            } else {
                if (net.ready_lanes() == 0) net.wait_ready();
                int lane = net.free_lane();
                if (lane < 0) throw std::runtime_error("no lane is ready (" + net.lane_spec + ")");
                Flight &f = flights[lane];
                f.clear();
                f.job.smoothing = s.smoothing;
                add_position(f, root_board, root_moves);
                net.submit(lane, &f.job);
                do net.collect(fin, true, net.lane_events.load()); while (fin.empty());
                if (f.job.failed) throw std::runtime_error("the network failed on lane " + net.lanes[lane]->kind);
                expand(t, 0, f.moves.data(), f.job.priors.data(), f.moves.size());
                cache.remember(key, f.moves, f.job.priors, (double)f.job.values[0]);
            }
        }

        std::vector<int> path;
        std::vector<Move> line, moves;
        Board board;                         // one board, set to each leaf's position in turn
        for (;;) {
            int seen = net.lane_events.load();
            land(false);
            if (t[t.root].proven > 0) break;     // a forced mate is found: nothing left to decide
            if (done + flying >= sims) {
                if (!flying) break;
                land(true, seen);
                continue;
            }
            if (time_up()) break;
            int lane = net.free_lane();
            if (lane < 0) {
                if (!flying && net.ready_lanes() == 0)
                    throw std::runtime_error("no lane is left to run the network (" + net.lane_spec + ")");
                land(true, seen);
                continue;
            }
            Flight &f = flights[lane];
            f.clear();
            f.job.smoothing = s.smoothing;
            int want = batch_of(lane);
            bool blocked = false, out_of_time = false;
            unsigned spins = 0;
            double fill_start = now(), land_before = stats.land_seconds;
            while (f.job.n < want && done + flying < sims) {
                if ((++spins & 31) == 0 && time_up()) { out_of_time = true; break; }
                if (net.done_count.load(std::memory_order_relaxed)) land(false);
                if (t[t.root].proven > 0) break;

                int node = t.root;
                path.clear(); path.push_back(node);
                line.clear();
                int depth = 0;
                while (t[node].has_children() && t[node].proven == 0) {
                    int picked = -1;
                    if (depth < s.forced_depth) picked = select_unvisited(t, node);
                    if (picked < 0) picked = s.fpu_on ? select_child_fpu(t, node) : select_child(t, node);
                    line.push_back(t.moves[picked]);
                    path.push_back(picked);
                    node = picked;
                    ++depth;
                }
                if (t[node].proven != 0) {       // known result: back it up, nothing to search
                    backup(t, path, (double)t[node].proven);
                    ++done;
                    continue;
                }
                if (t[node].pending) { blocked = true; break; }   // already out: wait for it

                board = root_board;
                for (Move m : line) board.make(m);
                Board::Key key = board.cache_key();
                const CacheEntry *hit = cache.get(key);
                auto air = hit ? in_air.end() : in_air.find(key);
                if (hit || air != in_air.end()) {
                    // a known position: only the history can make it a draw
                    if (board.halfmove >= 100 || board.is_repetition(3)) {
                        backup(t, path, -s.contempt);
                        ++done;
                        continue;
                    }
                    if (hit) {
                        expand(t, node, hit->moves.data(), hit->priors.data(), hit->moves.size());
                        backup(t, path, hit->value);
                        ++done;
                        ++stats.cache_hits;
                        continue;
                    }
                    add_virtual_loss(t, path);
                    t[node].pending = 1;
                    flights[air->second.first].add_leaf(node, air->second.second, path, key, false);
                    ++flying;
                    ++stats.shared;
                    continue;
                }
                moves.clear();
                board.legal_moves_py(moves);
                // leaf_terminal
                if (moves.empty()) {
                    double value = board.in_check() ? -1.0 : -s.contempt;
                    if (s.solver && value == -1.0) { t[node].proven = -1; t[node].mate = 0; }
                    backup(t, path, value);
                    if (s.solver && t[node].proven != 0) propagate(t, path);
                    ++done;
                    continue;
                }
                if (board.is_insufficient_material() || board.halfmove >= 100 || board.is_repetition(3)) {
                    backup(t, path, -s.contempt);
                    ++done;
                    continue;
                }
                add_virtual_loss(t, path);
                t[node].pending = 1;
                int slot = add_position(f, board, moves);
                f.add_leaf(node, slot, path, key, true);
                in_air[key] = {lane, slot};
                ++flying;
            }
            stats.fill_seconds += now() - fill_start - (stats.land_seconds - land_before);
            if (out_of_time) { cancel(f); break; }
            if (f.job.n > 0) {
                ++stats.batches;
                stats.sent += f.job.n;
                net.submit(lane, &f.job);
                continue;
            }
            if (blocked) {
                if (!flying) break;              // cannot happen: a pending leaf is always out
                land(true, seen);
            }
        }
        while (flying) land(true, net.lane_events.load());
        stats.sims = done;
        return t;
    }

    // ------------------------------------------------------------ many trees
    //
    // Several searches advanced in lockstep, for `v2cpp label`: each round
    // every tree collects its next batch of leaves exactly as run() does, and
    // all of them go to the network in one call, so the GPU sees one large
    // batch instead of many processes' small ones taking turns. Each tree's
    // search is run()'s (same batch size, virtual loss, cache, terminal
    // rules); only the network calls are shared.
    struct Job {
        Tree t;
        Board root;
        long long sims = 0, done = 0;
        bool finished = false;
        // Gumbel root (glabel): the root child this step's one simulation must
        // take (-1: ordinary PUCT selection), and the net's own value of the
        // root position, set by start_many (the completed-Q mix needs it).
        int forced_root = -1;
        double root_value = 0.0;
    };

    // Expand every job's root with one network call (run()'s first step).
    void start_many(const std::vector<Job *> &jobs) {
        Cache &cache = global_cache();
        cache.claim(net.path + "|" + net.backend + "|" + std::to_string(s.smoothing) + "|syzygy-off|castle-onto-rook",
                    s.cache_size ? s.cache_size : CACHE_SIZE);
        std::vector<const Board *> boards; std::vector<std::vector<int>> rows;
        std::vector<std::vector<Move>> kept_all(jobs.size());
        for (size_t j = 0; j < jobs.size(); ++j) {
            Job &job = *jobs[j];
            if ((int)job.root.history.size() > job.root.halfmove)
                job.root.history.erase(job.root.history.begin(),
                                       job.root.history.end() - job.root.halfmove);
            job.root.undos.clear();
            job.t = Tree{};
            job.t.nodes.reserve(1 << 12);
            job.t.nodes.push_back(Node{});
            job.t.moves.push_back(Move{});
            std::vector<Move> moves; job.root.legal_moves_py(moves);
            std::vector<int> idx;
            policy_indices(job.root, moves, kept_all[j], idx);
            boards.push_back(&job.root); rows.push_back(idx);
        }
        std::vector<std::vector<float>> pri; std::vector<double> val;
        net.evaluate(boards, rows, s.smoothing, pri, val);
        for (size_t j = 0; j < jobs.size(); ++j) {
            expand(jobs[j]->t, 0, kept_all[j], pri[j]);
            jobs[j]->root_value = val[j];
        }
    }

    // One round for every unfinished job; sets `finished` when a job is done.
    void step_many(const std::vector<Job *> &jobs) {
        struct Pending {
            int node; Board board; std::vector<int> path;
            std::vector<Move> moves; std::vector<int> indices;
            Board::Key key; bool hit;
            std::vector<float> hit_priors; double hit_value;
        };
        Cache &cache = global_cache();
        std::vector<std::vector<Pending>> pend(jobs.size());
        for (size_t j = 0; j < jobs.size(); ++j) {
            Job &job = *jobs[j];
            if (job.finished) continue;
            if (job.done >= job.sims) { job.finished = true; continue; }
            Tree &t = job.t;
            // A forced root child (Gumbel) means exactly one simulation this
            // step, down that child, whether it reaches a leaf or a terminal.
            const bool one = job.forced_root >= 0;
            long long want = one ? 1 : std::min<long long>(s.batch, job.sims - job.done);
            std::vector<Pending> &pending = pend[j];
            std::unordered_set<int> seen;
            long long attempts = 0;
            while ((long long)pending.size() < want && attempts < want * 3) {
                if (one && attempts > 0) break;
                ++attempts;
                int node = t.root;
                std::vector<int> path{node};
                std::vector<Move> line;
                while (t[node].has_children()) {
                    int picked = (one && node == t.root) ? job.forced_root
                               : s.fpu_on ? select_child_fpu(t, node) : select_child(t, node);
                    line.push_back(t.moves[picked]);
                    path.push_back(picked);
                    node = picked;
                }
                add_virtual_loss(t, path);
                if (seen.count(node)) { remove_virtual_loss(t, path); continue; }
                Board board = job.root;
                for (Move m : line) board.make(m);
                Board::Key key = board.cache_key();
                const CacheEntry *hit = cache.get(key);
                bool has_value = false;
                double value = 0.0;
                std::vector<Move> moves;
                if (hit) {
                    if (board.halfmove >= 100 || board.is_repetition(3)) { has_value = true; value = -s.contempt; }
                } else {
                    board.legal_moves_py(moves);
                    if (moves.empty()) { has_value = true; value = board.in_check() ? -1.0 : -s.contempt; }
                    else if (board.is_insufficient_material() || board.halfmove >= 100 || board.is_repetition(3)) {
                        has_value = true; value = -s.contempt;
                    }
                }
                if (has_value) {
                    remove_virtual_loss(t, path);
                    backup(t, path, value);
                    ++job.done;
                    continue;
                }
                seen.insert(node);
                Pending p{node, board, path, {}, {}, key, hit != nullptr, {}, 0.0};
                if (hit) { p.moves = hit->moves; p.hit_priors = hit->priors; p.hit_value = hit->value; }
                else policy_indices(board, moves, p.moves, p.indices);
                pending.push_back(std::move(p));
            }
            if (pending.empty() && attempts >= want * 3) job.finished = true;
        }

        // Every job's new positions to the network together, once per key.
        std::vector<std::pair<int, int>> todo;            // (job, pending index)
        std::unordered_map<Board::Key, int, KeyHash> first;
        for (size_t j = 0; j < jobs.size(); ++j)
            for (int i = 0; i < (int)pend[j].size(); ++i)
                if (!pend[j][i].hit && first.emplace(pend[j][i].key, (int)todo.size()).second)
                    todo.push_back({(int)j, i});
        std::vector<std::vector<float>> priors; std::vector<double> values;
        if (!todo.empty()) {
            std::vector<const Board *> boards; std::vector<std::vector<int>> rows;
            for (auto [j, i] : todo) { boards.push_back(&pend[j][i].board); rows.push_back(pend[j][i].indices); }
            net.evaluate(boards, rows, s.smoothing, priors, values);
            for (size_t k = 0; k < todo.size(); ++k) {
                Pending &e = pend[todo[k].first][todo[k].second];
                cache.remember(e.key, e.moves, priors[k], values[k]);
            }
        }
        for (size_t j = 0; j < jobs.size(); ++j) {
            Job &job = *jobs[j];
            for (auto &e : pend[j]) {
                const std::vector<float> *pr; double v;
                if (e.hit) { pr = &e.hit_priors; v = e.hit_value; }
                else { int k = first[e.key]; pr = &priors[k]; v = values[k]; }
                expand(job.t, e.node, e.moves, *pr);
                remove_virtual_loss(job.t, e.path);
                backup(job.t, e.path, v);
                ++job.done;
            }
        }
    }

    // Tree reuse. After the engine and its opponent have each moved, the
    // new position is a grandchild of the last search's root, and everything
    // below it is still valid: the same positions with the same history.
    // subtree() copies the part of `old` below the node that `line` leads to
    // into `out`, as a tree of its own (children stay next to each other, as
    // everywhere else). False if the line leaves the tree or ends on a node
    // that was never expanded - then there is nothing to keep.
    //
    // The new root is made to look like a root: a root is expanded without a
    // visit of its own, so its visits are the sum of its children's.
    static bool subtree(const Tree &old, const std::vector<Move> &line, Tree &out) {
        if (old.nodes.empty()) return false;
        int at = old.root;
        for (Move m : line) {
            const Node &n = old.nodes[at];
            int next = -1;
            for (int i = n.first; i < n.first + n.count; ++i)
                if (old.moves[i] == m) { next = i; break; }
            if (next < 0) return false;
            at = next;
        }
        if (!old.nodes[at].has_children()) return false;
        out = Tree{};
        out.nodes.push_back(old.nodes[at]);
        out.moves.push_back(Move{});
        for (size_t i = 0; i < out.nodes.size(); ++i) {
            int count = out.nodes[i].count;
            if (count <= 0) continue;
            int from = out.nodes[i].first, to = (int)out.nodes.size();
            out.nodes.insert(out.nodes.end(), old.nodes.begin() + from, old.nodes.begin() + from + count);
            out.moves.insert(out.moves.end(), old.moves.begin() + from, old.moves.begin() + from + count);
            out.nodes[i].first = to;
        }
        Node &r = out.nodes[0];
        double visits = 0.0, total = 0.0;
        for (int i = r.first; i < r.first + r.count; ++i) {
            visits += out.nodes[i].visits;
            total -= out.nodes[i].total;
        }
        r.visits = visits;
        r.total = total;
        r.prior = 0.0f;
        for (Node &n : out.nodes) n.pending = 0;
        return true;
    }

    static double visit_count(Tree &t) {
        double s = 0.0;
        Node &r = t[t.root];
        for (int i = r.first; i < r.first + r.count; ++i) s += t[i].visits;
        return s;
    }

    // choose: the most-visited root move; ties go to the earlier child
    // (Python's sort is stable). With solver proofs: the fastest proven mate
    // if there is one; otherwise never a move proven to lose while another
    // is not; and if every move loses, the one that loses slowest.
    static int choose(Tree &t) {
        Node &r = t[t.root];
        int mate = -1, best = -1, slowest = -1;
        for (int i = r.first; i < r.first + r.count; ++i) {
            const Node &c = t[i];
            if (c.proven < 0) { if (mate < 0 || c.mate < t[mate].mate) mate = i; }
            else if (c.proven > 0) { if (slowest < 0 || c.mate > t[slowest].mate) slowest = i; }
            else if (best < 0 || c.visits > t[best].visits) best = i;
        }
        return mate >= 0 ? mate : best >= 0 ? best : slowest;
    }

    // The root's proven result as UCI "mate N" moves (positive: the side to
    // move mates), or 0 when nothing is proven.
    static int mate_moves(Tree &t, int chosen) {
        const Node &c = t[chosen];
        if (c.proven < 0) return (c.mate + 2) / 2;      // our move, then c.mate plies
        if (c.proven > 0) return -((c.mate + 1) / 2);
        return 0;
    }

private:
    void expand(Tree &t, int node, const std::vector<Move> &moves, const std::vector<float> &priors) {
        expand(t, node, moves.data(), priors.data(), moves.size());
    }
    void expand(Tree &t, int node, const Move *moves, const float *priors, size_t n) {
        int first = (int)t.nodes.size();
        t.nodes.resize(t.nodes.size() + n);
        Node *c = t.nodes.data() + first;
        for (size_t i = 0; i < n; ++i) c[i].prior = priors[i];
        t.moves.insert(t.moves.end(), moves, moves + n);
        t[node].first = first;
        t[node].count = (int16_t)n;
    }

    int select_unvisited(Tree &t, int node) {
        Node &n = t[node];
        for (int i = n.first; i < n.first + n.count; ++i)
            if (t[i].visits == 0.0) return i;
        return -1;
    }

    int select_child(Tree &t, int node) {
        Node &n = t[node];
        double best_score = -std::numeric_limits<double>::infinity();
        int best = -1;
        double sqrt_visits = std::sqrt(n.visits);
        for (int i = n.first; i < n.first + n.count; ++i) {
            const Node &c = t[i];
            double nv = c.visits;
            double q = c.proven ? -(double)c.proven : (nv != 0.0) ? -(c.total / nv) : 0.0;
            double score = q + s.c_puct * (double)c.prior * sqrt_visits / (1 + nv);
            if (score > best_score) { best_score = score; best = i; }
        }
        return best;
    }

    // After `path`'s last node became proven: settle each ancestor that the
    // new proof decides, stopping at the first one it leaves open.
    static void propagate(Tree &t, const std::vector<int> &path) {
        for (int k = (int)path.size() - 2; k >= 0; --k) {
            Node &p = t[path[k]];
            if (p.proven != 0) return;
            int win = -1, worst = -1;          // a child the opponent loses at; the slowest loss
            bool all_lost = p.count > 0;
            for (int i = p.first; i < p.first + p.count; ++i) {
                const Node &c = t[i];
                if (c.proven < 0) { if (win < 0 || c.mate < t[win].mate) win = i; }
                else if (c.proven > 0) { if (worst < 0 || c.mate > t[worst].mate) worst = i; }
                else all_lost = false;
            }
            if (win >= 0) { p.proven = 1; p.mate = (int16_t)(t[win].mate + 1); }
            else if (all_lost) { p.proven = -1; p.mate = (int16_t)(t[worst].mate + 1); }
            else return;
        }
    }

    int select_child_fpu(Tree &t, int node) {
        Node &n = t[node];
        double explored = 0.0;
        for (int i = n.first; i < n.first + n.count; ++i)
            if (t[i].visits != 0.0) explored += (double)t[i].prior;
        double parent = n.visits != 0.0 ? n.total / n.visits : 0.0;
        double fpu = parent - s.fpu * std::sqrt(explored);
        double best_score = -std::numeric_limits<double>::infinity();
        int best = -1;
        double sqrt_visits = std::sqrt(n.visits);
        for (int i = n.first; i < n.first + n.count; ++i) {
            const Node &c = t[i];
            double nv = c.visits;
            double q = c.proven ? -(double)c.proven : (nv != 0.0) ? -(c.total / nv) : fpu;
            double score = q + s.c_puct * (double)c.prior * sqrt_visits / (1 + nv);
            if (score > best_score) { best_score = score; best = i; }
        }
        return best;
    }

    static void remove_virtual_loss(Tree &t, const int *path, int n) {
        for (int i = 1; i < n; ++i) {
            t[path[i]].visits -= VIRTUAL_LOSS;
            t[path[i]].total -= VIRTUAL_LOSS;
        }
    }
    static void backup(Tree &t, const int *path, int n, double value) {
        for (int i = n - 1; i >= 0; --i) {
            t[path[i]].visits += 1;
            t[path[i]].total += value;
            value = -value;
        }
    }
    static void add_virtual_loss(Tree &t, const std::vector<int> &path) {
        for (size_t i = 1; i < path.size(); ++i) {
            t[path[i]].visits += VIRTUAL_LOSS;
            t[path[i]].total += VIRTUAL_LOSS;
        }
    }
    static void remove_virtual_loss(Tree &t, const std::vector<int> &path) {
        for (size_t i = 1; i < path.size(); ++i) {
            t[path[i]].visits -= VIRTUAL_LOSS;
            t[path[i]].total -= VIRTUAL_LOSS;
        }
    }
    static void backup(Tree &t, const std::vector<int> &path, double value) {
        for (int i = (int)path.size() - 1; i >= 0; --i) {
            t[path[i]].visits += 1;
            t[path[i]].total += value;
            value = -value;
        }
    }
};

}  // namespace v2
