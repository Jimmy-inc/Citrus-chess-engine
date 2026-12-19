// main.cpp - Citrus v2 in C++: uci_v2.py's protocol driving mcts.h.
//
//   v2cpp                      UCI engine, as uci_v2.py (the default)
//   v2cpp play [--ckpt X.pt] [--sims N] [--black] [--cpuct C] [--contempt C]
//              [--batch B] [--backend mps|ane] [--fen "FEN"] [--moves "e2e4 e7e5 ..."]
//                              play it in the terminal, as search_v2.py
//
// Backend: mps (default) runs the net on the GPU through libtorch and is
// bit-identical to the Python engine; ane runs it on the Neural Engine
// through Core ML (export_coreml.py), ~2.3x faster, 16-bit, not identical.
// More than one processor at once (lanes, see net.h and Search::run_lanes):
// --backend ane+gpu (Neural Engine and GPU, ~1.9x the Neural Engine alone)
// or ane+gpu+cpu (~2.05x); also the UCI option Backend. These search a
// little differently from mps and ane (which stay as they were, and
// identical to the Python engine on mps), and keep the tree between moves.
// --backend torch is that search on libtorch's own device (CUDA, MPS or the
// CPU), for any machine; torch+torch keeps two batches going on it.
// tree also takes --batch B and --cache N (positions the cache holds).
//   v2cpp tree FILE SIMS [--keep-cache]
//                              search each "FEN|moves" line for SIMS
//                              simulations and print the root's children -
//                              compared against search_v2.py by
//                              v2cpp_check.py
//   v2cpp perft DEPTH ["FEN"]  count positions, to check the move generator
//   v2cpp label --out FILE [--first N] [--count N] [--sims 800] [--ckpt X.pt]
//                              search positions from data/evals_d22.bin and
//                              write the search's visits and value, as
//                              training data for train_search.py
//
// The Checkpoint option takes the same .pt path as uci_v2.py and loads the
// TorchScript copy beside it (export_torchscript.py writes X.ts for X.pt).

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>

#include "board.h"
#include "mcts.h"
#include "net.h"

using namespace ch;
using namespace v2;

static const char *ENGINE_NAME = "chessbot-v2-cpp";
static const char *ENGINE_AUTHOR = "jimmy";
static const char *DEFAULT_CKPT = "checkpoints/mix_best.pt";
// The caps on one search exist for memory, not time: a tree node is ~35
// bytes, ~1.3 GB a million simulations, and a Slurm job that goes over its
// --mem is killed on the spot (the game is then lost on time). uci_v2.py had
// 300,000 / 150,000, set for the Python engine's ~2,000 sims/s; the C++
// engine raised them to 1,000,000 / 600,000 (Oct 16). Nov 10: 3,000,000 /
// 2,400,000, because with tree reuse a long classical think reached 1M in
// ~30 s. Memory: one 4M-simulation search on the torch backend peaked at
// 9.75 GB (tree ~5.2 GB, the rest libtorch/CUDA and the cache). The worst
// case is a ponder hit: the whole previous tree stays in kept_tree (for a
// ponder miss) until the ponder search, which grows on to MAX_SIMS after the
// hit, has moved - two full trees at once. At 3M that is ~3.9 + 3.9 GB plus
// ~4.6 GB, ~12.7 GB with lichess-bot, inside the bot job's 16 GB. 4M would be
// ~15.3 GB. Freeing the old tree at ponderhit would allow more.
// Only how long it may search changes, not how it searches.
static const int MIN_SIMS = 32, MAX_SIMS = 3000000, MOVES_TO_GO = 30;
static const int PONDER_SIMS = 2400000;

static std::mutex out_lock;
static void out(const std::string &line) {
    std::lock_guard<std::mutex> g(out_lock);
    std::cout << line << "\n" << std::flush;
}

static std::string ts_path(const std::string &ckpt) {
    if (ckpt.size() > 3 && ckpt.substr(ckpt.size() - 3) == ".pt")
        return ckpt.substr(0, ckpt.size() - 3) + ".ts";
    return ckpt;
}

// python-chess board.is_game_over(claim_draw=True)
static bool game_over_claim(Board &b) {
    std::vector<Move> legal; b.legal_moves_py(legal);
    if (legal.empty()) return true;                         // mate or stalemate
    if (b.is_insufficient_material()) return true;
    if (b.halfmove >= 150) return true;                     // seventy-five moves
    if (b.is_repetition(5)) return true;                    // fivefold
    if (b.halfmove >= 100) return true;                     // fifty moves, claimable
    if (b.halfmove >= 99)
        for (Move m : legal) {
            bool zeroing = b.sq[m.from] % 6 == PAWN || b.is_capture(m);
            if (zeroing) continue;
            b.make(m);
            std::vector<Move> replies; b.legal_moves(replies);
            bool fifty = b.halfmove >= 100 && !replies.empty();
            b.unmake(m);
            if (fifty) return true;
        }
    // threefold, now or after one of the legal moves
    std::unordered_map<U64, int> seen;
    U64 cur = b.rep_key();
    seen[cur] += 1;
    for (int i = (int)b.history.size() - 1; i >= 0; --i) {
        if (b.history[i].irreversible) break;
        seen[b.history[i].rep_key] += 1;
    }
    if (seen[cur] >= 3) return true;
    for (Move m : legal) {
        b.make(m);
        U64 k = b.rep_key();
        b.unmake(m);
        auto it = seen.find(k);
        if (it != seen.end() && it->second >= 2) return true;
    }
    return false;
}

// ---------------------------------------------------------------- engine

struct Engine {
    Net net;
    bool loaded = false;
    std::string ckpt_path = DEFAULT_CKPT;
    std::string backend = "mps";
    Board board;
    int sims = DEFAULT_SIMS;
    Settings settings;
    // uci_v2.py starts at 1,500 (the Python engine's speed). The C++ engine
    // runs ~10,000 on the cluster GPU, and lichess-bot starts a fresh engine
    // every game, so at 1,500 the first move of every game hit the
    // "estimate x budget x 3" cap at ~45% of its time. The estimate only
    // sets a ceiling - the deadline decides - so starting high is safe, and
    // it still updates from measured speed after every move.
    double sims_per_second = 10000.0;

    std::thread search;
    std::shared_ptr<SearchLimit> limit;
    std::atomic<bool> pondering{false};
    std::atomic<bool> ponder_hit{false};      // the search in progress was confirmed by ponderhit
    std::vector<std::string> ponder_tokens;
    Board ponder_board;

    // Tree reuse (lane backends only; mps and ane search every move from
    // scratch, as the Python engine does). The position as the GUI gave it -
    // where it started and the moves since - and the last search's tree with
    // the position it was grown for. When the next search's position is that
    // one plus some moves, the part of the tree below them is carried over.
    // Touched only while no search is running, or by the search thread itself.
    std::string pos_start = "startpos";
    std::vector<Move> pos_moves;
    Tree kept_tree;
    std::string kept_start;
    std::vector<Move> kept_moves;
    bool kept = false;
    // above this the kept tree is dropped rather than grown further (~1 GB)
    static constexpr size_t KEEP_NODES = 30000000;

    void forget_tree() { kept = false; kept_tree = Tree{}; }

    void load() {
        if (loaded) return;
        net.load(ts_path(ckpt_path), backend);
        loaded = true;
        out("info string loaded checkpoint " + ckpt_path + " step " + std::to_string(net.step)
            + (net.parallel() ? " on " + net.device_name()
               : backend == "ane" ? " on the Neural Engine" : ""));
    }

    void cmd_uci() {
        std::string version;
        try { load(); version = std::to_string(net.blocks) + "x" + std::to_string(net.channels)
                                + "-s" + std::to_string(net.step); }
        catch (std::exception &) { version = "unloaded"; }
        out(std::string("id name ") + ENGINE_NAME + " " + version);
        out(std::string("id author ") + ENGINE_AUTHOR);
        out(std::string("option name Checkpoint type string default ") + DEFAULT_CKPT);
        out("option name Sims type spin default " + std::to_string(DEFAULT_SIMS) + " min "
            + std::to_string(MIN_SIMS) + " max " + std::to_string(MAX_SIMS));
        out("option name CPuct type string default 2.5");
        out("option name Contempt type string default 0.0");
        out("option name Material type string default 0.0");
        out("option name Batch type spin default " + std::to_string(DEFAULT_BATCH) + " min 1 max 512");
        out("option name Quiesce type spin default 0 min 0 max 8");
        out("option name Smooth type string default 0.0");
        out("option name Forced type spin default 0 min 0 max 4");
        out("option name Syzygy type string default syzygy");
        out("option name Backend type combo default mps var mps var ane var ane+gpu var ane+gpu+cpu var torch var torch+torch var cuda2 var cuda2x2");
        out("option name CacheSize type spin default 0 min 0 max 50000000");
        out("option name Ponder type check default false");
        out("option name Solver type check default true");
        out("uciok");
    }

    void cmd_setoption(const std::vector<std::string> &tok) {
        auto it = std::find(tok.begin(), tok.end(), "name");
        if (it == tok.end()) return;
        auto vt = std::find(tok.begin(), tok.end(), "value");
        std::string name, value;
        for (auto i = it + 1; i != tok.end() && i != vt; ++i) name += (name.empty() ? "" : " ") + *i;
        if (vt != tok.end())
            for (auto i = vt + 1; i != tok.end(); ++i) value += (value.empty() ? "" : " ") + *i;
        std::string key;
        for (char c : name) key += (char)std::tolower(c);
        try {
            if (key == "checkpoint") {
                if (value != ckpt_path) { ckpt_path = value; loaded = false; }
            } else if (key == "sims") sims = std::max(MIN_SIMS, std::min(MAX_SIMS, std::stoi(value)));
            else if (key == "cpuct") settings.c_puct = std::stod(value);
            else if (key == "contempt") settings.contempt = std::stod(value);
            else if (key == "batch") settings.lane_batch = settings.batch = std::max(1, std::min(512, std::stoi(value)));
            else if (key == "cachesize") settings.cache_size = (size_t)std::max(0LL, std::min(50000000LL, std::stoll(value)));
            else if (key == "smooth") settings.smoothing = std::max(0.0, std::min(1.0, std::stod(value)));
            else if (key == "forced") settings.forced_depth = std::max(0, std::min(4, std::stoi(value)));
            else if (key == "solver") settings.solver = value != "false" && value != "0";
            else if (key == "backend") {
                std::string b = Net::known_backend(value) ? value : "mps";
                if (b != backend) { backend = b; loaded = false; }
            }
            else if (key == "material" && std::stod(value) != 0.0)
                out("info string Material is not ported to the C++ engine; ignored");
            else if (key == "quiesce" && std::stoi(value) != 0)
                out("info string Quiesce is not ported to the C++ engine; ignored");
            // Syzygy: accepted, but tablebases are not ported yet
        } catch (std::exception &) {}
    }

    void cmd_position(const std::vector<std::string> &tok) {
        if (tok.size() < 2) return;
        size_t i;
        if (tok[1] == "startpos") {
            board.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
            pos_start = "startpos";
            i = 2;
        } else if (tok[1] == "fen") {
            std::string fen;
            for (i = 2; i < tok.size() && tok[i] != "moves"; ++i) fen += (fen.empty() ? "" : " ") + tok[i];
            board.set_fen(fen);
            pos_start = fen;
        } else return;
        pos_moves.clear();
        if (i < tok.size() && tok[i] == "moves")
            for (++i; i < tok.size(); ++i) {
                Move m = board.parse_uci(tok[i]);
                if (m.null()) break;
                board.make(m);
                pos_moves.push_back(m);
            }
    }

    // uci_v2.budget_sims: (simulation cap, seconds or 0 for none)
    std::pair<long long, double> budget_sims(const std::vector<std::string> &tok, const Board &b) {
        std::unordered_map<std::string, long long> p;
        for (size_t i = 0; i < tok.size(); ++i) {
            const std::string &t = tok[i];
            if (t == "wtime" || t == "btime" || t == "winc" || t == "binc" || t == "movetime"
                || t == "nodes" || t == "movestogo" || t == "depth") {
                if (i + 1 < tok.size()) {
                    try { size_t used; long long v = std::stoll(tok[i + 1], &used);
                          if (used == tok[i + 1].size()) p[t] = v; } catch (std::exception &) {}
                }
            }
        }
        if (p.count("nodes"))
            return {std::max<long long>(MIN_SIMS, std::min<long long>(MAX_SIMS, p["nodes"])), 0.0};
        double seconds;
        if (p.count("movetime")) seconds = p["movetime"] / 1000.0;
        else if (p.count("wtime") || p.count("btime")) {
            bool white = b.side == WHITE;
            double ours = (p.count(white ? "wtime" : "btime") ? p[white ? "wtime" : "btime"] : 60000) / 1000.0;
            double inc = (p.count(white ? "winc" : "binc") ? p[white ? "winc" : "binc"] : 0) / 1000.0;
            long long togo = p.count("movestogo") ? p["movestogo"] : MOVES_TO_GO;
            if (togo == 0) togo = MOVES_TO_GO;
            seconds = ours / togo + inc * 0.8;
            seconds = std::min(seconds, ours * 0.3);
        } else return {sims, 0.0};
        // uci_v2.py kept 15% of every budget spare for network lag. That is
        // already covered: lichess-bot subtracts the time since the opponent
        // moved plus its own move_overhead before passing the clock on, the
        // budget never exceeds 30% of the clock, and Lichess compensates lag.
        // A fixed 0.1 s keeps a little room without throwing away ~15% of
        // every long search (e.g. 3.6 s of a 24 s move).
        seconds = std::max(0.05, seconds - 0.1);
        long long cap = (long long)(sims_per_second * seconds * 3);
        return {std::max<long long>(MIN_SIMS, std::min<long long>(MAX_SIMS * sims_scale(), cap)), seconds};
    }

    // The Core ML lanes run about twice as fast as the GPU alone, so their
    // caps are doubled (6M / 4.8M; two trees of up to ~7.8 GB each at a
    // ponder hit, so play the Mac with pondering off or keep other work
    // light). Not for torch lanes: they run inside a Slurm job's memory
    // limit (see MAX_SIMS).
    long long sims_scale() const { return net.coreml_lanes() ? 2 : 1; }

    void cmd_go(const std::vector<std::string> &tok) {
        if (pondering) cmd_stop();
        wait();
        load();
        bool ponder = std::find(tok.begin(), tok.end(), "ponder") != tok.end();
        Board b = board;
        limit = std::make_shared<SearchLimit>();
        pondering = ponder;
        ponder_hit = false;
        if (ponder) { ponder_tokens = tok; ponder_board = b; }
        search = std::thread(&Engine::think, this, b, tok, ponder, limit, pos_start, pos_moves);
    }

    // The search thread. A failure inside the search (a lane that stops
    // answering, memory) must not take the engine down mid-game or leave the
    // GUI waiting on the clock: report it and play a legal move.
    void think(Board b, std::vector<std::string> tok, bool ponder, std::shared_ptr<SearchLimit> lim,
               std::string start, std::vector<Move> moves) {
        try {
            think_inner(b, tok, ponder, lim, start, moves);
        } catch (std::exception &ex) {
            out(std::string("info string error: ") + ex.what());
            forget_tree();
            while (ponder && pondering && !lim->stopped)
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            std::vector<Move> legal; b.legal_moves_py(legal);
            out("bestmove " + (legal.empty() ? std::string("0000") : move_uci(legal[0])));
        }
    }

    void think_inner(Board b, std::vector<std::string> tok, bool ponder, std::shared_ptr<SearchLimit> lim,
                     std::string start, std::vector<Move> moves) {
        prefer_fast_cores();
        auto hold = [&]() {
            while (ponder && pondering && !lim->stopped)
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
        };
        // Only a position with no legal move ends things here. A threefold or
        // fifty-move draw is over only once someone claims it, and Lichess
        // plays on until then, so the engine must still move: answering 0000
        // in a perpetual check lost a drawn game on time (Nov 1). The search
        // expands the root's moves whatever its own repetition count.
        std::vector<Move> legal; b.legal_moves_py(legal);
        if (legal.empty()) { hold(); out("bestmove 0000"); return; }

        long long n;
        bool timed = false;
        if (ponder) n = PONDER_SIMS * sims_scale();
        else {
            auto bs = budget_sims(tok, b);
            n = bs.first;
            if (bs.second != 0.0) { lim->deadline = now() + bs.second; timed = true; }
        }
        double t_start = now();
        Search s(net);
        s.s = settings;

        // Carry over the part of the last tree that lies below this position.
        Tree seed;
        long long carried = 0;
        if (net.parallel() && kept && kept_start == start && kept_moves.size() <= moves.size()
            && std::equal(kept_moves.begin(), kept_moves.end(), moves.begin())) {
            std::vector<Move> line(moves.begin() + kept_moves.size(), moves.end());
            if (Search::subtree(kept_tree, line, seed) && seed.nodes.size() <= KEEP_NODES)
                carried = (long long)Search::visit_count(seed);
            else seed = Tree{};
        }
        // A ponder search may turn out to be for the wrong reply, and then
        // the old tree is the one to carry over from; otherwise it is done with.
        if (!ponder) forget_tree();
        // "go nodes N" (and the Sims option) asks for a tree of N simulations:
        // the ones carried over count. A clock decides by time alone.
        if (!ponder && !timed) n = std::max(0LL, n - carried);

        Tree t = s.run_lanes(b, n, 0.0, lim.get(), MIN_SIMS_BEFORE_DEADLINE,
                             carried ? &seed : nullptr);       // run() itself unless the backend has lanes
        hold();
        double elapsed = std::max(now() - t_start, 1e-6);
        long long actual = (long long)Search::visit_count(t);
        long long fresh = actual - carried;                     // simulations this search ran itself
        if (!ponder && fresh > 0) sims_per_second = 0.7 * sims_per_second + 0.3 * (fresh / elapsed);

        int best = Search::choose(t);
        Move move = t.moves[best];
        double score = -t[best].value();
        // the expected reply: the chosen move's most-visited child
        Node &bn = t[best];
        int reply = -1;
        for (int i = bn.first; bn.count && i < bn.first + bn.count; ++i)
            if (reply < 0 || t[i].visits > t[reply].visits) reply = i;
        if (reply >= 0 && t[reply].visits == 0.0) reply = -1;
        std::string pv = move_uci(move) + (reply >= 0 ? " " + move_uci(t.moves[reply]) : "");
        int mate = Search::mate_moves(t, best);
        std::string sc = mate ? "mate " + std::to_string(mate) : "cp " + std::to_string((long long)(score * 400));
        if (carried)
            out("info string carried over " + std::to_string(carried) + " simulations from the last search");
        for (auto &l : net.lanes)
            if (l->dead && !l->reported) {
                l->reported = true;
                out("info string lane " + l->kind + ":" + std::to_string(l->batch) + " is not running ("
                    + l->error + "); carrying on with the others");
            }
        out("info depth 1 nodes " + std::to_string(actual) + " nps " + std::to_string((long long)(fresh / elapsed))
            + " time " + std::to_string((long long)(elapsed * 1000)) + " score " + sc + " pv " + pv);
        std::string best_line = "bestmove " + move_uci(move) + (reply >= 0 ? " ponder " + move_uci(t.moves[reply]) : "");
        // Keep this tree for the next search - unless it was a ponder search
        // that was called off (the opponent played something else): then the
        // tree before it, still kept, is the one that leads to the real game.
        if (net.parallel() && (!ponder || ponder_hit)) {
            kept_tree = std::move(t);
            kept_start = start;
            kept_moves = moves;
            kept = true;
        }
        out(best_line);
    }

    void cmd_ponderhit() {
        if (!search.joinable() || !pondering) return;
        auto bs = budget_sims(ponder_tokens, ponder_board);
        limit->deadline = now() + bs.second;
        ponder_hit = true;
        pondering = false;
    }

    void cmd_stop() {
        if (search.joinable()) {
            limit->stopped = true;
            pondering = false;
            wait();
        }
    }

    void wait() { if (search.joinable()) search.join(); }
};

static int uci() {
    Engine e;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::vector<std::string> tok; std::string t;
        while (in >> t) tok.push_back(t);
        if (tok.empty()) continue;
        const std::string &c = tok[0];
        try {
            if (c == "uci") e.cmd_uci();
            else if (c == "isready") { e.load(); e.net.wait_ready(); out("readyok"); }
            else if (c == "setoption") { e.cmd_stop(); e.forget_tree(); e.cmd_setoption(tok); }
            else if (c == "ucinewgame") {
                e.cmd_stop(); e.forget_tree();
                e.board = Board(); e.pos_start = "startpos"; e.pos_moves.clear();
            }
            else if (c == "position") { e.cmd_stop(); e.cmd_position(tok); }
            else if (c == "go") e.cmd_go(tok);
            else if (c == "ponderhit") e.cmd_ponderhit();
            else if (c == "stop") e.cmd_stop();
            else if (c == "quit") break;
        } catch (std::exception &ex) {
            out(std::string("info string error: ") + ex.what());
        }
    }
    e.cmd_stop();
    return 0;
}

// ---------------------------------------------------------------- tests


// ---------------------------------------------------------------- play

// Standard algebraic notation, as python-chess's board.san() writes it.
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

// search_v2.show: python-chess's board printout; for a human playing Black
// the original shows board.mirror().transform(flip_vertical), which is the
// same layout with the colours (letter cases) swapped.
static void show(const Board &b, bool human_is_white) {
    const char *glyph = "PNBRQKpnbrqk";
    std::printf("\n");
    for (int r = 7; r >= 0; --r) {
        for (int f = 0; f < 8; ++f) {
            int p = b.sq[r * 8 + f];
            char c = p < 0 ? '.' : glyph[p];
            if (!human_is_white && p >= 0) c = (char)(c ^ 32);
            std::printf("%c%s", c, f < 7 ? " " : "");
        }
        std::printf("\n");
    }
    std::printf("\n");
}

static Move parse_move(Board &b, std::string text) {
    std::string bare = text;
    while (!bare.empty() && (bare.back() == '+' || bare.back() == '#')) bare.pop_back();
    std::vector<Move> legal; b.legal_moves(legal);
    for (Move m : legal) {
        std::string s = san(b, m);
        while (!s.empty() && (s.back() == '+' || s.back() == '#')) s.pop_back();
        if (s == bare || (bare == "0-0" && s == "O-O") || (bare == "0-0-0" && s == "O-O-O")) return m;
    }
    for (Move m : legal) if (move_uci(m) == text) return m;
    return Move{};
}

static std::string result_text(Board &b) {
    std::vector<Move> legal; b.legal_moves(legal);
    if (legal.empty() && b.in_check()) return b.side == WHITE ? "0-1" : "1-0";
    return "1/2-1/2";
}

// The position as FEN, the way python-chess writes it (en passant square
// only when a capture there is legal).
static std::string board_fen(Board &b) {
    const char *glyph = "PNBRQKpnbrqk";
    std::string f;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int c = 0; c < 8; ++c) {
            int p = b.sq[r * 8 + c];
            if (p < 0) { ++empty; continue; }
            if (empty) { f += char('0' + empty); empty = 0; }
            f += glyph[p];
        }
        if (empty) f += char('0' + empty);
        if (r) f += '/';
    }
    f += b.side == WHITE ? " w " : " b ";
    std::string cast;
    if (b.castling & 1) cast += 'K';
    if (b.castling & 2) cast += 'Q';
    if (b.castling & 4) cast += 'k';
    if (b.castling & 8) cast += 'q';
    f += cast.empty() ? "-" : cast;
    f += " ";
    f += (b.ep != NO_SQ && b.has_legal_ep()) ? sq_name(b.ep) : std::string("-");
    return f + " " + std::to_string(b.halfmove) + " " + std::to_string(b.fullmove);
}

static int cmd_play(int argc, char **argv) {
    std::string ckpt = DEFAULT_CKPT, backend = "mps", start_fen, start_moves;
    long long sims = DEFAULT_SIMS;
    Settings st;
    bool human_is_white = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--ckpt") ckpt = next();
        else if (a == "--sims") sims = std::atoll(next().c_str());
        else if (a == "--cpuct") st.c_puct = std::atof(next().c_str());
        else if (a == "--contempt") st.contempt = std::atof(next().c_str());
        else if (a == "--batch") st.lane_batch = st.batch = std::atoi(next().c_str());
        else if (a == "--cache") st.cache_size = (size_t)std::atoll(next().c_str());
        else if (a == "--black") human_is_white = false;
        else if (a == "--backend") backend = next();
        else if (a == "--fen") start_fen = next();
        else if (a == "--moves") start_moves = next();
    }
    // Starting position: a FEN (default the initial position), then any
    // moves played from it - those count for repetitions, as in a real game.
    Board board;
    if (!start_fen.empty() && !board.set_fen(start_fen)) {
        std::fprintf(stderr, "could not read the FEN: %s\n", start_fen.c_str());
        return 1;
    }
    {
        std::istringstream ms(start_moves); std::string mv;
        while (ms >> mv) {
            Move m = parse_move(board, mv);
            if (m.null()) { std::fprintf(stderr, "--moves: %s is not legal here\n", mv.c_str()); return 1; }
            board.make(m);
        }
    }
    Net net; net.load(ts_path(ckpt), backend);
    std::string dev = net.device_name();
    std::printf("%s  (%dx%d, step %lld)  [C++]\n", ckpt.c_str(), net.blocks, net.channels, net.step);
    std::printf("%lld sims per move on %s, batch %d\n", sims, dev.c_str(), st.batch);
    std::printf("cpuct %g  |  contempt %g  |  material 0.0  |  quiesce 0\n", st.c_puct, st.contempt);
    std::printf("you are %s\n", human_is_white ? "White" : "Black");
    if (!start_fen.empty() || !start_moves.empty())
        std::printf("starting from %s\n", board_fen(board).c_str());
    std::printf("commands: board, fen, undo, quit\n\n");

    std::vector<Move> played;
    show(board, human_is_white);
    Search search(net);
    search.s = st;
    while (!game_over_claim(board)) {
        if ((board.side == WHITE) == human_is_white) {
            std::printf("your move: ");
            std::fflush(stdout);
            std::string text;
            if (!std::getline(std::cin, text)) return 0;
            while (!text.empty() && std::isspace((unsigned char)text.back())) text.pop_back();
            while (!text.empty() && std::isspace((unsigned char)text.front())) text.erase(0, 1);
            if (text == "quit" || text == "exit") return 0;
            if (text == "board") { show(board, human_is_white); continue; }
            if (text == "fen") { std::printf("%s\n", board_fen(board).c_str()); continue; }
            if (text == "undo") {
                if (played.size() >= 2) {
                    for (int k = 0; k < 2; ++k) { board.unmake(played.back()); played.pop_back(); }
                    show(board, human_is_white);
                }
                continue;
            }
            Move m = parse_move(board, text);
            if (m.null()) { std::printf("not a legal move\n"); continue; }
            board.make(m); played.push_back(m);
        } else {
            double t0 = now();
            Tree t = search.run_lanes(board, sims);
            double elapsed = now() - t0;
            int best = Search::choose(t);
            // the top three by visits, ties in list order (Python's stable sort)
            Node &r = t[t.root];
            std::vector<int> ranked;
            for (int i = r.first; i < r.first + r.count; ++i) ranked.push_back(i);
            std::stable_sort(ranked.begin(), ranked.end(),
                             [&](int x, int y) { return t[x].visits > t[y].visits; });
            // the move played first: with a proven mate it need not be the most visited
            std::stable_partition(ranked.begin(), ranked.end(), [&](int x) { return x == best; });
            // a move the solver has proven shows as #N (it mates in N) or #-N
            // (it is mated in N) instead of its value
            std::string summary;
            for (size_t k = 0; k < ranked.size() && k < 3; ++k) {
                char buf[64];
                int mk = Search::mate_moves(t, ranked[k]);
                if (mk) std::snprintf(buf, sizeof buf, "%s%s %lldv #%d", k ? ", " : "",
                                      san(board, t.moves[ranked[k]]).c_str(),
                                      (long long)t[ranked[k]].visits, mk);
                else std::snprintf(buf, sizeof buf, "%s%s %lldv %+.2f", k ? ", " : "",
                                   san(board, t.moves[ranked[k]]).c_str(),
                                   (long long)t[ranked[k]].visits, -t[ranked[k]].value());
                summary += buf;
            }
            int mate = Search::mate_moves(t, best);
            double done = Search::visit_count(t);   // the solver can stop before `sims`
            Move m = t.moves[best];
            std::string s = san(board, m);
            board.make(m); played.push_back(m);
            std::printf("\nbot plays %s   (%.1fs, %.0f sims/s)\n", s.c_str(), elapsed, done / std::max(elapsed, 1e-6));
            if (mate > 0) std::printf("  forced mate: the bot mates in %d\n", mate);
            else if (mate < 0) std::printf("  forced mate: the bot is mated in %d whatever it plays\n", -mate);
            std::printf("  searched: %s\n", summary.c_str());
        }
        show(board, human_is_white);
    }
    std::printf("game over: %s\n", result_text(board).c_str());
    return 0;
}

static int cmd_tree(int argc, char **argv) {
    if (argc < 4) { std::cerr << "tree FILE SIMS [--keep-cache] [--solver] [--ckpt X.pt]\n"; return 1; }
    long long n = std::atoll(argv[3]);
    bool keep = false, solver = false;    // off: the tree must match Python's
    std::string ckpt = DEFAULT_CKPT, backend = "mps";
    int batch = 0;
    size_t cache_size = 0;
    long long hits = 0, shared = 0, batches = 0, sent = 0;
    double fill = 0.0, land = 0.0;
    for (int i = 4; i < argc; ++i) {
        if (std::string(argv[i]) == "--batch" && i + 1 < argc) batch = std::atoi(argv[++i]);
        if (std::string(argv[i]) == "--cache" && i + 1 < argc) cache_size = (size_t)std::atoll(argv[++i]);
        if (std::string(argv[i]) == "--keep-cache") keep = true;
        if (std::string(argv[i]) == "--solver") solver = true;
        if (std::string(argv[i]) == "--ckpt" && i + 1 < argc) ckpt = argv[++i];
        if (std::string(argv[i]) == "--backend" && i + 1 < argc) backend = argv[++i];
    }
    Net net; net.load(ts_path(ckpt), backend);
    std::fprintf(stderr, "network on %s%s\n", net.device_name().c_str(),
                 net.device_priors ? ", priors on the device" : "");
    std::ifstream in(argv[2]);
    std::string line;
    double total_time = 0; long long total_sims = 0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        size_t bar = line.find('|');
        Board b; b.set_fen(line.substr(0, bar));
        if (bar != std::string::npos) {
            std::istringstream ms(line.substr(bar + 1)); std::string mv;
            while (ms >> mv) { Move m = b.parse_uci(mv); if (m.null()) break; b.make(m); }
        }
        if (!keep) global_cache().clear();
        Search s(net);
        s.s.solver = solver;
        if (batch > 0) s.s.lane_batch = s.s.batch = batch;
        s.s.cache_size = cache_size;
        double t0 = now();
        Tree t = s.run_lanes(b, n);
        total_time += now() - t0;
        hits += s.stats.cache_hits; shared += s.stats.shared; batches += s.stats.batches; sent += s.stats.sent;
        fill += s.stats.fill_seconds; land += s.stats.land_seconds;
        total_sims += (long long)Search::visit_count(t);
        Node &r = t[t.root];
        std::printf("%s", move_uci(t.moves[Search::choose(t)]).c_str());
        for (int i = r.first; i < r.first + r.count; ++i)
            std::printf(" %s:%.17g:%.17g", move_uci(t.moves[i]).c_str(), t[i].visits, t[i].total);
        std::printf("\n");
    }
    if (net.parallel()) {
        std::fprintf(stderr, "%.0f simulations a second on %s\n", total_sims / total_time,
                     net.device_name().c_str());
        for (auto &l : net.lanes)
            std::fprintf(stderr, "  %-3s batch %2d: %6.0f positions/s, busy %3.0f%% of the time, %.1f positions a call\n",
                         l->kind.c_str(), l->batch, l->positions / total_time,
                         100.0 * l->seconds / total_time,
                         l->calls ? (double)l->positions / l->calls : 0.0);
        std::fprintf(stderr, "  %lld batches, %lld positions sent; %lld leaves from the cache, %lld shared a position in flight\n",
                     batches, sent, hits, shared);
        std::fprintf(stderr, "  the search thread: %.1f%% of the time collecting leaves (%.1f us each), %.1f%% applying results\n",
                     100.0 * fill / total_time, 1e6 * fill / std::max<double>(1.0, (double)total_sims),
                     100.0 * land / total_time);
    } else
        std::fprintf(stderr, "%.0f simulations a second; network %.0f%% of search time\n",
                     total_sims / total_time, 100.0 * net.net_seconds / total_time);
    return 0;
}

// ---------------------------------------------------------------- label
//
// Search positions from an eval-record file (extract_evals.py's 72-byte
// records, e.g. data/evals_d22.bin) and write what the search found, as
// training data for a new net (train_search.py). One SearchLabel per
// position, appended as it goes, so a killed run resumes where it stopped.
//
// Positions are visited in a fixed pseudo-random order over the file's
// training part (all but the last VAL records, held out as train_v2.py
// does): position i of the order is record (A * i + B) mod N, a permutation
// of the records for A coprime to N. A process labels order positions
// FIRST .. FIRST + COUNT - 1, so processes given disjoint ranges never
// label the same record.
//
// --trees K keeps K positions in flight and advances their searches in
// lockstep (Search::step_many), sending all their leaves to the network in
// one call: one process with big batches instead of several processes
// taking turns on the GPU. Labels are still written in order. On the Mac
// 1 and 8 trees gave byte-identical files, as did --fast-softmax 0 and 1.

#pragma pack(push, 1)
struct EvalRecord {
    int8_t pieces[64], stm, castling, ep, from_sq, to_sq, promo;
    int16_t cp;
};
const int LABEL_MOVES = 24;
struct SearchLabel {
    uint32_t idx;                   // record number in the eval file
    int16_t value;                  // root value for the side to move, x 32767
    uint8_t n;                      // moves stored (0: no legal moves, skip)
    uint8_t flags;                  // bit 0: only one legal move
    uint16_t move[LABEL_MOVES];     // policy index, as the net's output
    uint16_t visits[LABEL_MOVES];   // root visits, most-visited first
};
#pragma pack(pop)
static_assert(sizeof(EvalRecord) == 72, "eval record layout");
static_assert(sizeof(SearchLabel) == 104, "label record layout");

static std::string fen_from_record(const EvalRecord &r) {
    // pieces: 0 empty, 1-6 white P N B R Q K, 7-12 black (extract.PIECE_ID)
    std::string fen;
    for (int rank = 7; rank >= 0; --rank) {
        int empty = 0;
        for (int file = 0; file < 8; ++file) {
            int p = r.pieces[rank * 8 + file];
            if (p <= 0) { ++empty; continue; }
            if (empty) { fen += char('0' + empty); empty = 0; }
            char c = "pnbrqk"[(p - 1) % 6];
            fen += p <= 6 ? char(c - 32) : c;
        }
        if (empty) fen += char('0' + empty);
        if (rank) fen += '/';
    }
    fen += r.stm ? " w " : " b ";
    std::string cast;
    if (r.castling & 1) cast += 'K';
    if (r.castling & 2) cast += 'Q';
    if (r.castling & 4) cast += 'k';
    if (r.castling & 8) cast += 'q';
    fen += cast.empty() ? "-" : cast;
    if (r.ep >= 0) fen += std::string(" ") + char('a' + (r.ep & 7)) + char('1' + (r.ep >> 3));
    else fen += " -";
    return fen + " 0 1";
}

static uint64_t gcd64(uint64_t a, uint64_t b) { while (b) { uint64_t t = a % b; a = b; b = t; } return a; }

static int cmd_label(int argc, char **argv) {
    std::string ckpt = DEFAULT_CKPT, evals = "data/evals_d22.bin", outp, backend = "mps";
    long long first = 0, count = -1, sims = 800, val = 200000, report = 1000;
    int trees = 8;
    bool fast = true;
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string a = argv[i], v = argv[i + 1];
        if (a == "--ckpt") ckpt = v;
        else if (a == "--evals") evals = v;
        else if (a == "--out") outp = v;
        else if (a == "--first") first = std::atoll(v.c_str());
        else if (a == "--count") count = std::atoll(v.c_str());
        else if (a == "--sims") sims = std::atoll(v.c_str());
        else if (a == "--val") val = std::atoll(v.c_str());
        else if (a == "--backend") backend = v;
        else if (a == "--report") report = std::atoll(v.c_str());
        else if (a == "--trees") trees = std::max(1, std::atoi(v.c_str()));
        else if (a == "--fast-softmax") fast = v != "0";
        else { std::cerr << "label: unknown option " << a << "\n"; return 1; }
    }
    if (outp.empty()) {
        std::cerr << "label --out FILE [--first N] [--count N] [--sims 800] [--ckpt X.pt]\n"
                     "      [--evals data/evals_d22.bin] [--val 200000] [--backend mps|ane]\n"
                     "      [--trees 8] [--fast-softmax 1]\n";
        return 1;
    }
    std::ifstream ev(evals, std::ios::binary | std::ios::ate);
    if (!ev) { std::cerr << "cannot open " << evals << "\n"; return 1; }
    long long records = (long long)ev.tellg() / (long long)sizeof(EvalRecord);
    uint64_t N = (uint64_t)std::max(0LL, records - std::min(val, records / 100));
    uint64_t A = 2654435761ULL, B = 97ULL;
    while (gcd64(A % N, N) != 1) ++A;
    if (count < 0 || first + count > (long long)N) count = std::max(0LL, (long long)N - first);

    // Resume: whole records already in the output file are done.
    long long done = 0;
    {
        std::ifstream o(outp, std::ios::binary | std::ios::ate);
        if (o) done = (long long)o.tellg() / (long long)sizeof(SearchLabel);
    }
    FILE *out_file = std::fopen(outp.c_str(), "ab");
    if (!out_file) { std::cerr << "cannot write " << outp << "\n"; return 1; }
    // Drop a partial record left by a kill, so appends stay aligned.
    if (std::fseek(out_file, 0, SEEK_END) == 0 && std::ftell(out_file) != done * (long)sizeof(SearchLabel)) {
        std::fclose(out_file);
        std::filesystem::resize_file(outp, done * sizeof(SearchLabel));
        out_file = std::fopen(outp.c_str(), "ab");
    }

    Net net; net.load(ts_path(ckpt), backend);
    net.fast_softmax = fast;
    std::fprintf(stderr, "label: %s on %s, %lld sims, %d trees in lockstep%s; order positions "
                 "%lld-%lld of %llu (%lld already done)\n", ckpt.c_str(), net.device_name().c_str(),
                 sims, trees, fast ? "" : ", exact softmax", first, first + count - 1,
                 (unsigned long long)N, done);
    Search s(net);
    double t0 = now(), last = t0;
    long long since = 0, next_start = done, next_write = done;
    std::map<long long, SearchLabel> ready;      // finished out of order, waiting
    std::vector<Search::Job> pool(trees);
    std::vector<long long> seq(trees, -1);       // order position in each slot
    std::vector<uint32_t> rec(trees);
    std::vector<int> nlegal(trees);

    // Load the next position into a slot; positions with nothing to search
    // are labelled at once (n = 0) and the slot tries the next one.
    auto load = [&](int slot) -> bool {
        while (next_start < count) {
            long long k = next_start++;
            uint64_t idx = (uint64_t)(((unsigned __int128)A * (uint64_t)(first + k) + B) % N);
            EvalRecord r;
            ev.seekg((std::streamoff)(idx * sizeof(EvalRecord)));
            ev.read(reinterpret_cast<char *>(&r), sizeof r);
            Search::Job &job = pool[slot];
            job = Search::Job{};
            std::vector<Move> legal;
            if (job.root.set_fen(fen_from_record(r))) job.root.legal_moves_py(legal);
            if (legal.empty()) {
                SearchLabel lab{}; lab.idx = (uint32_t)idx;
                ready[k] = lab;
                continue;
            }
            job.sims = sims;
            seq[slot] = k; rec[slot] = (uint32_t)idx; nlegal[slot] = (int)legal.size();
            return true;
        }
        seq[slot] = -1;
        return false;
    };
    auto finish = [&](int slot) {
        Tree &t = pool[slot].t;
        Node &root = t[t.root];
        SearchLabel lab{};
        lab.idx = rec[slot];
        std::vector<int> kids;
        for (int c = root.first; c < root.first + root.count; ++c)
            if (t[c].visits > 0) kids.push_back(c);
        // most-visited first; ties keep the engine's move order
        std::stable_sort(kids.begin(), kids.end(),
                         [&](int x, int y) { return t[x].visits > t[y].visits; });
        std::vector<Move> moves, kept; std::vector<int> pidx;
        for (int c : kids) moves.push_back(t.moves[c]);
        policy_indices(pool[slot].root, moves, kept, pidx);
        lab.n = (uint8_t)std::min<size_t>(kept.size(), LABEL_MOVES);
        for (int j = 0; j < lab.n; ++j) {
            lab.move[j] = (uint16_t)pidx[j];
            lab.visits[j] = (uint16_t)std::min(65535.0, t[kids[j]].visits);
        }
        double v = root.value();
        lab.value = (int16_t)std::lround(std::max(-1.0, std::min(1.0, v)) * 32767.0);
        lab.flags = nlegal[slot] == 1 ? 1 : 0;
        ready[seq[slot]] = lab;
        pool[slot].t = Tree{};                    // free the tree's memory
    };

    std::vector<Search::Job *> fresh, live;
    for (int k = 0; k < trees; ++k) if (load(k)) fresh.push_back(&pool[k]);
    while (true) {
        if (!fresh.empty()) { s.start_many(fresh); fresh.clear(); }
        live.clear();
        for (int k = 0; k < trees; ++k) if (seq[k] >= 0) live.push_back(&pool[k]);
        if (live.empty() && ready.empty()) break;
        if (!live.empty()) s.step_many(live);
        for (int k = 0; k < trees; ++k)
            if (seq[k] >= 0 && pool[k].finished) {
                finish(k);
                if (load(k)) fresh.push_back(&pool[k]);
            }
        // write in order, so a resume can trust the file length
        for (auto it = ready.find(next_write); it != ready.end(); it = ready.find(next_write)) {
            std::fwrite(&it->second, sizeof(SearchLabel), 1, out_file);
            ready.erase(it);
            ++next_write; ++since;
            if (next_write % report == 0 || next_write == count) {
                std::fflush(out_file);
                double tn = now();
                std::fprintf(stderr, "label: %lld/%lld  %.1f positions/s  (%.0f overall)  network %.0f%% of the time\n",
                             next_write, count, since / (tn - last), (next_write - done) / (tn - t0),
                             100.0 * net.net_seconds / (tn - t0));
                last = tn; since = 0;
            }
        }
        if (live.empty() && ready.empty() && next_start >= count) break;
    }
    std::fclose(out_file);
    return 0;
}

// ---------------------------------------------------------------- glabel
//
// Gumbel AlphaZero targets (Danihelka et al., "Policy improvement by
// planning with Gumbel", ICLR 2022) for the continuous training loop.
// Positions arrive as 72-byte EvalRecords on stdin (nnue/stream_records, the
// BT4 binpack stream); each is searched with N simulations and written as a
// GumbelLabel, in chunks of --chunk labels (DIR/PREFIX-000001.glab, written
// as .part and renamed when full, so a reader only ever sees whole chunks).
//
// The root, per the paper and DeepMind's mctx (gumbel_muzero_policy):
//   - Gumbel-top-k: g(a) ~ Gumbel(0,1); consider the M moves with the
//     largest g(a) + logits(a) (logits = log prior over the legal moves).
//   - Sequential Halving by mctx's visit table: simulation k goes to the
//     considered move with exactly table[k] visits and the largest
//     g + logits + sigma(completedQ); the table halves the field each phase.
//   - sigma(q) = (c_visit + max_b N(b)) * c_scale * (q + 1) / 2, the paper's
//     board-game setting (c_visit 50, c_scale 1; values in [-1, 1] mapped to
//     [0, 1]).
//   - completedQ(a) = Q(a) if visited, else v_mix: the net's root value
//     mixed with the prior-weighted Q of the visited moves (paper App. D).
// Below the root the search is the engine's ordinary PUCT. Targets:
//   policy  pi' = softmax(logits + sigma(completedQ)) over every legal move
//           (the top LABEL_MOVES kept), which trains all moves, not only the
//           visited ones
//   value   the improved policy's value, sum_a pi'(a) completedQ(a) (not the
//           mean of the backups, which Sequential Halving's forced visits
//           to poor moves bias downwards: see finish below)
// --ckpt is re-read when the file changes (checked every --reload seconds):
// the learner publishes new weights by atomic rename, and the next steps use
// them. Trees already in flight finish with the new net.

#pragma pack(push, 1)
struct GumbelLabel {
    EvalRecord rec;                 // the position, with the stream's own score and played move
    int16_t value;                  // search root value for the side to move, x 32767
    int16_t net_value;              // the net's own value of the root, x 32767
    uint8_t n;                      // moves stored (0: no legal moves)
    uint8_t flags;                  // bit 0: only one legal move
    uint16_t chosen;                // policy index of the move the Gumbel search picks
    uint16_t move[LABEL_MOVES];     // policy index, as the net's output
    uint16_t prob[LABEL_MOVES];     // improved policy pi' x 65535, largest first
};
#pragma pack(pop)
static_assert(sizeof(GumbelLabel) == 176, "gumbel label layout");

// mctx get_sequence_of_considered_visits: the visit count the simulation
// k's move must have, for M considered moves and N simulations.
static std::vector<int> considered_visits(int m, int n) {
    std::vector<int> seq;
    if (m <= 1) { for (int i = 0; i < n; ++i) seq.push_back(i); return seq; }
    int log2m = (int)std::ceil(std::log2((double)m));
    std::vector<int> visits(m, 0);
    int considered = m;
    while ((int)seq.size() < n) {
        int extra = std::max(1, (int)(n / (log2m * considered)));
        for (int e = 0; e < extra; ++e) {
            for (int i = 0; i < considered; ++i) seq.push_back(visits[i]);
            for (int i = 0; i < considered; ++i) ++visits[i];
        }
        considered = std::max(2, considered / 2);
    }
    seq.resize(n);
    return seq;
}

static int cmd_glabel(int argc, char **argv) {
    std::string ckpt, outdir, prefix = "g", backend = "mps";
    long long sims = 32, chunk = 200000, report = 20000, limit = -1;
    int trees = 512, m_top = 16;
    double c_visit = 50.0, c_scale = 1.0, reload_s = 60.0;
    uint64_t seed = 1;
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string a = argv[i], v = argv[i + 1];
        if (a == "--ckpt") ckpt = v;
        else if (a == "--out-dir") outdir = v;
        else if (a == "--prefix") prefix = v;
        else if (a == "--sims") sims = std::atoll(v.c_str());
        else if (a == "--m") m_top = std::max(1, std::atoi(v.c_str()));
        else if (a == "--trees") trees = std::max(1, std::atoi(v.c_str()));
        else if (a == "--chunk") chunk = std::max(1LL, std::atoll(v.c_str()));
        else if (a == "--report") report = std::max(1LL, std::atoll(v.c_str()));
        else if (a == "--limit") limit = std::atoll(v.c_str());
        else if (a == "--c-visit") c_visit = std::atof(v.c_str());
        else if (a == "--c-scale") c_scale = std::atof(v.c_str());
        else if (a == "--reload") reload_s = std::atof(v.c_str());
        else if (a == "--seed") seed = std::strtoull(v.c_str(), nullptr, 10);
        else if (a == "--backend") backend = v;
        else { std::cerr << "glabel: unknown option " << a << "\n"; return 1; }
    }
    if (ckpt.empty() || outdir.empty()) {
        std::cerr << "glabel --ckpt NET.ts --out-dir DIR [--prefix P] [--sims 32] [--m 16] [--trees 512]\n"
                     "       [--chunk 200000] [--c-visit 50] [--c-scale 1] [--reload 60] [--seed S]\n"
                     "       [--limit N] [--backend mps]   (positions: 72-byte records on stdin)\n";
        return 1;
    }
    std::filesystem::create_directories(outdir);
    Net net; net.load(ckpt, backend);
    auto mtime = std::filesystem::last_write_time(ckpt);
    double last_check = now();
    Search s(net);
    s.s.batch = 1;
    std::mt19937_64 rng(seed * 0x9E3779B97F4A7C15ULL + 1);
    std::uniform_real_distribution<double> unif(1e-12, 1.0);
    std::map<int, std::vector<int>> tables;
    auto table = [&](int m) -> const std::vector<int> & {
        auto it = tables.find(m);
        if (it == tables.end()) it = tables.emplace(m, considered_visits(m, (int)sims)).first;
        return it->second;
    };
    std::fprintf(stderr, "glabel: %s on %s, %lld sims, top %d, %d trees, c_visit %.0f c_scale %.2f, chunks of %lld -> %s/%s-*.glab\n",
                 ckpt.c_str(), net.device_name().c_str(), sims, m_top, trees, c_visit, c_scale,
                 chunk, outdir.c_str(), prefix.c_str());

    struct Root { std::vector<double> g, logit; std::vector<int> cand; EvalRecord rec; int nlegal = 0; bool live = false; };
    std::vector<Search::Job> pool(trees);
    std::vector<Root> st(trees);
    long long read = 0, written = 0, chunk_no = 0, in_chunk = 0, since = 0;
    bool eof = false;
    FILE *out = nullptr;
    std::string part_path;
    auto open_chunk = [&]() {
        ++chunk_no;
        char name[64]; std::snprintf(name, sizeof name, "%s-%06lld.glab", prefix.c_str(), chunk_no);
        part_path = outdir + "/" + name + ".part";
        out = std::fopen(part_path.c_str(), "wb");
        if (!out) throw std::runtime_error("cannot write " + part_path);
        in_chunk = 0;
    };
    auto close_chunk = [&]() {
        if (!out) return;
        std::fclose(out); out = nullptr;
        if (in_chunk == 0) { std::filesystem::remove(part_path); return; }
        std::string done = part_path.substr(0, part_path.size() - 5);
        std::filesystem::rename(part_path, done);
    };
    open_chunk();

    // completed Q of every root child (parent's view) and max visits
    auto completed = [&](Search::Job &job, std::vector<double> &cq, double &max_n) {
        Tree &t = job.t; Node &r = t[t.root];
        cq.assign(r.count, 0.0);
        double sum_n = 0.0, sum_p = 0.0, wq = 0.0; max_n = 0.0;
        for (int i = 0; i < r.count; ++i) {
            const Node &c = t[r.first + i];
            if (c.visits > 0) {
                cq[i] = c.proven ? -(double)c.proven : -(c.total / c.visits);
                sum_n += c.visits;
                sum_p += std::max((double)c.prior, 1e-12);
            }
            max_n = std::max(max_n, c.visits);
        }
        for (int i = 0; i < r.count; ++i) {
            const Node &c = t[r.first + i];
            if (c.visits > 0) wq += std::max((double)c.prior, 1e-12) * cq[i] / sum_p;
        }
        double vmix = sum_n > 0 ? (job.root_value + sum_n * wq) / (sum_n + 1.0) : job.root_value;
        for (int i = 0; i < r.count; ++i) if (t[r.first + i].visits <= 0) cq[i] = vmix;
    };
    auto sigma = [&](double q, double max_n) { return (c_visit + max_n) * c_scale * (q + 1.0) * 0.5; };

    auto load = [&](int k) -> bool {
        while (!eof && (limit < 0 || read < limit)) {
            EvalRecord r;
            if (std::fread(&r, sizeof r, 1, stdin) != 1) { eof = true; break; }
            ++read;
            Search::Job &job = pool[k];
            job = Search::Job{};
            std::vector<Move> legal;
            if (!job.root.set_fen(fen_from_record(r))) continue;
            job.root.legal_moves_py(legal);
            if (legal.empty()) continue;
            job.sims = sims;
            st[k] = Root{}; st[k].rec = r; st[k].nlegal = (int)legal.size(); st[k].live = true;
            return true;
        }
        st[k].live = false;
        return false;
    };
    // after start_many: Gumbel noise and the considered set
    auto prepare = [&](int k) {
        Tree &t = pool[k].t; Node &r = t[t.root];
        Root &R = st[k];
        R.g.resize(r.count); R.logit.resize(r.count);
        std::vector<std::pair<double, int>> order;
        for (int i = 0; i < r.count; ++i) {
            R.logit[i] = std::log(std::max((double)t[r.first + i].prior, 1e-12));
            R.g[i] = -std::log(-std::log(unif(rng)));
            order.push_back({R.g[i] + R.logit[i], i});
        }
        std::sort(order.begin(), order.end(), [](auto &a, auto &b) { return a.first > b.first; });
        int m = std::min<int>(m_top, r.count);
        for (int i = 0; i < m; ++i) R.cand.push_back(order[i].second);
    };
    auto pick = [&](int k) {
        Search::Job &job = pool[k]; Tree &t = job.t; Node &r = t[t.root];
        Root &R = st[k];
        const std::vector<int> &tab = table((int)R.cand.size());
        int want = tab[std::min<long long>(job.done, (long long)tab.size() - 1)];
        std::vector<double> cq; double max_n;
        completed(job, cq, max_n);
        int best = -1, fallback = -1; double best_s = -1e300, least = 1e300;
        for (int i : R.cand) {
            double v = t[r.first + i].visits;
            if (v < least) { least = v; fallback = i; }
            if ((int)std::lround(v) != want) continue;
            double sc = R.g[i] + R.logit[i] + sigma(cq[i], max_n);
            if (sc > best_s) { best_s = sc; best = i; }
        }
        job.forced_root = r.first + (best >= 0 ? best : fallback);
    };
    auto finish = [&](int k) {
        Search::Job &job = pool[k]; Tree &t = job.t; Node &r = t[t.root];
        Root &R = st[k];
        std::vector<double> cq; double max_n;
        completed(job, cq, max_n);
        std::vector<double> z(r.count);
        double zmax = -1e300;
        for (int i = 0; i < r.count; ++i) { z[i] = R.logit[i] + sigma(cq[i], max_n); zmax = std::max(zmax, z[i]); }
        double sum = 0.0;
        for (double &v : z) { v = std::exp(v - zmax); sum += v; }
        // value target: the improved policy's value, sum_a pi'(a) completedQ(a).
        // Not the mean of the simulations' backups: Sequential Halving spends
        // half its budget visiting 16 candidates once each, many of them poor,
        // so that mean was 0.21 below the net's own value on average (91% of
        // positions lower; error vs Stockfish 0.233 against the net's 0.116)
        // and a learner trained on it doubled its value error (Nov 20).
        double vpi = 0.0;
        for (int i = 0; i < r.count; ++i) vpi += (z[i] / sum) * cq[i];
        std::vector<int> ord(r.count);
        for (int i = 0; i < r.count; ++i) ord[i] = i;
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return z[a] > z[b]; });
        GumbelLabel lab{};
        lab.rec = R.rec;
        auto pidx_of = [&](int i) -> int {
            std::vector<Move> mv{t.moves[r.first + i]}, kept; std::vector<int> idx;
            policy_indices(job.root, mv, kept, idx);
            return idx.empty() ? -1 : idx[0];
        };
        int stored = 0;
        for (int i : ord) {
            if (stored == LABEL_MOVES) break;
            int p = pidx_of(i);
            if (p < 0) continue;
            lab.move[stored] = (uint16_t)p;
            lab.prob[stored] = (uint16_t)std::lround(std::min(1.0, z[i] / sum) * 65535.0);
            ++stored;
        }
        lab.n = (uint8_t)stored;
        double mv = 0.0; for (int i : R.cand) mv = std::max(mv, t[r.first + i].visits);
        int chosen = -1; double cs = -1e300;
        for (int i : R.cand) {
            if (t[r.first + i].visits < mv) continue;
            double sc = R.g[i] + R.logit[i] + sigma(cq[i], max_n);
            if (sc > cs) { cs = sc; chosen = i; }
        }
        int cp = chosen >= 0 ? pidx_of(chosen) : -1;
        lab.chosen = (uint16_t)(cp < 0 ? 0 : cp);
        lab.value = (int16_t)std::lround(std::max(-1.0, std::min(1.0, vpi)) * 32767.0);
        lab.net_value = (int16_t)std::lround(std::max(-1.0, std::min(1.0, job.root_value)) * 32767.0);
        lab.flags = R.nlegal == 1 ? 1 : 0;
        std::fwrite(&lab, sizeof lab, 1, out);
        ++written; ++in_chunk; ++since;
        if (in_chunk >= chunk) { close_chunk(); open_chunk(); }
        job.t = Tree{};
        st[k].live = false;
    };

    double t0 = now(), last = t0;
    std::vector<Search::Job *> fresh, live;
    std::vector<int> fresh_k;
    for (int k = 0; k < trees; ++k) if (load(k)) { fresh.push_back(&pool[k]); fresh_k.push_back(k); }
    while (true) {
        if (!fresh.empty()) {
            s.start_many(fresh);
            for (int k : fresh_k) prepare(k);
            fresh.clear(); fresh_k.clear();
        }
        live.clear();
        for (int k = 0; k < trees; ++k)
            if (st[k].live) { pick(k); live.push_back(&pool[k]); }
        if (live.empty()) break;
        s.step_many(live);
        for (int k = 0; k < trees; ++k)
            if (st[k].live && pool[k].done >= pool[k].sims) {
                finish(k);
                if (load(k)) { fresh.push_back(&pool[k]); fresh_k.push_back(k); }
            }
        double tn = now();
        if (written > 0 && since >= report) {
            std::fprintf(stderr, "glabel: %lld labelled  %.1f positions/s  (%.1f overall)  network %.0f%% of the time\n",
                         written, since / (tn - last), written / (tn - t0), 100.0 * net.net_seconds / (tn - t0));
            last = tn; since = 0;
        }
        if (tn - last_check > reload_s) {
            last_check = tn;
            std::error_code ec;
            auto mt = std::filesystem::last_write_time(ckpt, ec);
            if (!ec && mt != mtime) {
                mtime = mt;
                net.load(ckpt, backend);
                global_cache().clear();
                std::fprintf(stderr, "glabel: reloaded %s after %lld labels\n", ckpt.c_str(), written);
            }
        }
    }
    // a partial last chunk is still data: keep it under its final name
    close_chunk();
    std::fprintf(stderr, "glabel: done, %lld positions read, %lld labelled\n", read, written);
    return 0;
}

// ---------------------------------------------------------------- plabel
//
// Self-play search labels for the self-updating loop (Jimmy, Nov 30): the
// srch24 recipe (`label`: an 800-simulation PUCT search, target = the root's
// visit distribution and the root value) on positions streamed on stdin, as
// `glabel` takes them (nnue/stream_records, BT4 binpacks), with the current net
// re-read when the learner publishes. Labels are written in glabel's layout
// (GumbelLabel, 176 bytes, *.glab chunks) so train_gumbel.py reads them as they
// are: prob = root visits / root visits in total (24 most visited, most first),
// value = the root's search value for the side to move (Node::value, as
// `label`), net_value = the net's own value of the root, chosen = the most
// visited move. Ordinary PUCT throughout (forced_root stays -1).
static int cmd_plabel(int argc, char **argv) {
    std::string ckpt, outdir, prefix = "p", backend = "mps";
    long long sims = 800, chunk = 50000, report = 5000, limit = -1;
    int trees = 32;
    double reload_s = 60.0;
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string a = argv[i], v = argv[i + 1];
        if (a == "--ckpt") ckpt = v;
        else if (a == "--out-dir") outdir = v;
        else if (a == "--prefix") prefix = v;
        else if (a == "--sims") sims = std::atoll(v.c_str());
        else if (a == "--trees") trees = std::max(1, std::atoi(v.c_str()));
        else if (a == "--chunk") chunk = std::max(1LL, std::atoll(v.c_str()));
        else if (a == "--report") report = std::max(1LL, std::atoll(v.c_str()));
        else if (a == "--limit") limit = std::atoll(v.c_str());
        else if (a == "--reload") reload_s = std::atof(v.c_str());
        else if (a == "--backend") backend = v;
        else { std::cerr << "plabel: unknown option " << a << "\n"; return 1; }
    }
    if (ckpt.empty() || outdir.empty()) {
        std::cerr << "plabel --ckpt NET.ts --out-dir DIR [--prefix P] [--sims 800] [--trees 32]\n"
                     "       [--chunk 50000] [--reload 60] [--limit N] [--backend mps]\n"
                     "       (positions: 72-byte records on stdin)\n";
        return 1;
    }
    std::filesystem::create_directories(outdir);
    Net net; net.load(ckpt, backend);
    auto mtime = std::filesystem::last_write_time(ckpt);
    double last_check = now();
    Search s(net);
    std::fprintf(stderr, "plabel: %s on %s, %lld sims, %d trees, leaf batch %d, chunks of %lld -> %s/%s-*.glab\n",
                 ckpt.c_str(), net.device_name().c_str(), sims, trees, s.s.batch, chunk,
                 outdir.c_str(), prefix.c_str());

    std::vector<Search::Job> pool(trees);
    std::vector<EvalRecord> recs(trees);
    std::vector<int> nlegal(trees);
    std::vector<char> live(trees, 0);
    long long read = 0, written = 0, chunk_no = 0, in_chunk = 0, since = 0;
    bool eof = false;
    FILE *out = nullptr;
    std::string part_path;
    auto open_chunk = [&]() {
        ++chunk_no;
        char name[64]; std::snprintf(name, sizeof name, "%s-%06lld.glab", prefix.c_str(), chunk_no);
        part_path = outdir + "/" + name + ".part";
        out = std::fopen(part_path.c_str(), "wb");
        if (!out) throw std::runtime_error("cannot write " + part_path);
        in_chunk = 0;
    };
    auto close_chunk = [&]() {
        if (!out) return;
        std::fclose(out); out = nullptr;
        if (in_chunk == 0) { std::filesystem::remove(part_path); return; }
        std::filesystem::rename(part_path, part_path.substr(0, part_path.size() - 5));
    };
    open_chunk();

    auto load = [&](int k) -> bool {
        while (!eof && (limit < 0 || read < limit)) {
            EvalRecord r;
            if (std::fread(&r, sizeof r, 1, stdin) != 1) { eof = true; break; }
            ++read;
            Search::Job &job = pool[k];
            job = Search::Job{};
            std::vector<Move> legal;
            if (!job.root.set_fen(fen_from_record(r))) continue;
            job.root.legal_moves_py(legal);
            if (legal.empty()) continue;
            job.sims = sims;
            recs[k] = r; nlegal[k] = (int)legal.size(); live[k] = 1;
            return true;
        }
        live[k] = 0;
        return false;
    };
    auto finish = [&](int k) {
        Search::Job &job = pool[k]; Tree &t = job.t; Node &root = t[t.root];
        std::vector<int> kids;
        double total = 0.0;
        for (int c = root.first; c < root.first + root.count; ++c)
            if (t[c].visits > 0) { kids.push_back(c); total += t[c].visits; }
        std::stable_sort(kids.begin(), kids.end(), [&](int x, int y) { return t[x].visits > t[y].visits; });
        std::vector<Move> moves, kept; std::vector<int> pidx;
        for (int c : kids) moves.push_back(t.moves[c]);
        policy_indices(job.root, moves, kept, pidx);
        GumbelLabel lab{};
        lab.rec = recs[k];
        lab.n = (uint8_t)std::min<size_t>(kept.size(), LABEL_MOVES);
        for (int j = 0; j < lab.n; ++j) {
            lab.move[j] = (uint16_t)pidx[j];
            lab.prob[j] = (uint16_t)std::lround(std::min(1.0, t[kids[j]].visits / std::max(total, 1.0)) * 65535.0);
        }
        lab.chosen = lab.n ? lab.move[0] : 0;
        lab.value = (int16_t)std::lround(std::max(-1.0, std::min(1.0, root.value())) * 32767.0);
        lab.net_value = (int16_t)std::lround(std::max(-1.0, std::min(1.0, job.root_value)) * 32767.0);
        lab.flags = nlegal[k] == 1 ? 1 : 0;
        std::fwrite(&lab, sizeof lab, 1, out);
        ++written; ++in_chunk; ++since;
        if (in_chunk >= chunk) { close_chunk(); open_chunk(); }
        job.t = Tree{};
        live[k] = 0;
    };

    double t0 = now(), last = t0;
    std::vector<Search::Job *> fresh, act;
    for (int k = 0; k < trees; ++k) if (load(k)) fresh.push_back(&pool[k]);
    while (true) {
        if (!fresh.empty()) { s.start_many(fresh); fresh.clear(); }
        act.clear();
        for (int k = 0; k < trees; ++k) if (live[k]) act.push_back(&pool[k]);
        if (act.empty()) break;
        s.step_many(act);
        for (int k = 0; k < trees; ++k)
            if (live[k] && pool[k].finished) {
                finish(k);
                if (load(k)) fresh.push_back(&pool[k]);
            }
        double tn = now();
        if (written > 0 && since >= report) {
            std::fprintf(stderr, "plabel: %lld labelled  %.1f positions/s  (%.1f overall)  network %.0f%% of the time\n",
                         written, since / (tn - last), written / (tn - t0), 100.0 * net.net_seconds / (tn - t0));
            last = tn; since = 0;
        }
        if (tn - last_check > reload_s) {
            last_check = tn;
            std::error_code ec;
            auto mt = std::filesystem::last_write_time(ckpt, ec);
            if (!ec && mt != mtime) {
                mtime = mt;
                net.load(ckpt, backend);
                global_cache().clear();
                std::fprintf(stderr, "plabel: reloaded %s after %lld labels\n", ckpt.c_str(), written);
            }
        }
    }
    close_chunk();
    std::fprintf(stderr, "plabel: done, %lld positions read, %lld labelled\n", read, written);
    return 0;
}

// v2cpp perft DEPTH ["FEN"]: count the positions DEPTH moves ahead, to
// check the move generator against known numbers (the opening position:
// 4,865,609 at depth 5, 119,060,324 at depth 6).
static int cmd_perft(int argc, char **argv) {
    if (argc < 3) { std::cerr << "perft DEPTH [\"FEN\"]\n"; return 1; }
    Board b;
    if (argc > 3 && !b.set_fen(argv[3])) { std::cerr << "could not read the FEN\n"; return 1; }
    double t0 = now();
    U64 n = perft(b, std::max(1, std::atoi(argv[2])));
    double dt = std::max(now() - t0, 1e-9);
    std::printf("%llu positions in %.2fs (%.1fM a second)\n", (unsigned long long)n, dt, n / dt / 1e6);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && std::string(argv[1]) == "perft") return cmd_perft(argc, argv);
    if (argc > 1 && std::string(argv[1]) == "label") {
        try { return cmd_label(argc, argv); }
        catch (std::exception &e) { std::cerr << e.what() << "\n"; return 1; }
    }
    if (argc > 1 && std::string(argv[1]) == "plabel") {
        try { return cmd_plabel(argc, argv); }
        catch (std::exception &e) { std::cerr << e.what() << "\n"; return 1; }
    }
    if (argc > 1 && std::string(argv[1]) == "glabel") {
        try { return cmd_glabel(argc, argv); }
        catch (std::exception &e) { std::cerr << e.what() << "\n"; return 1; }
    }
    std::ios::sync_with_stdio(false);
    if (argc > 1 && std::string(argv[1]) == "play") {
        try { return cmd_play(argc, argv); }
        catch (std::exception &e) { std::cerr << e.what() << "\n"; return 1; }
    }
    if (argc > 1 && std::string(argv[1]) == "tree") {
        try { return cmd_tree(argc, argv); }
        catch (std::exception &e) { std::cerr << e.what() << "\n"; return 1; }
    }
    return uci();
}
