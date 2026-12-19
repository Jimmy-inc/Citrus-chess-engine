// net.h - the Citrus v2 network for the C++ engine, through libtorch.
//
// The model is the TorchScript file from export_torchscript.py: the same
// BatchNorm-folded network search_v2.load builds, traced. libtorch is the
// library PyTorch itself runs on, so the same input on the same device goes
// through the same kernels - on the Mac's MPS the outputs were checked
// bit-identical to the Python engine's.
//
// Mirrors search_v2.py:
//   encode    encoding_v2.encode_boards, uint8 planes moved to the device
//             and converted to float there
//   priors    evaluate_leaves' CPU path (used whenever the device is not
//             CUDA): the whole logit rows come back, each legal move's
//             logits are picked out and softmaxed in float32 on the CPU
//   indices   encoding_v2.policy_indices, castling looked up king-onto-rook
#pragma once

#include <ATen/Context.h>
#include <torch/script.h>
#ifdef V2CPP_CUDA
// CUDA graphs for the torch lanes (Linux builds with libtorch_cuda; the
// Makefile defines V2CPP_CUDA there)
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <iostream>
#include <optional>
#endif

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#ifdef __APPLE__
#include <pthread.h>
#include <pthread/qos.h>
#endif
#ifdef __linux__
#include <sched.h>
#endif

#include "board.h"
#ifdef __APPLE__
#include "coreml_bridge.h"
#endif

namespace v2 {

using ch::Board;
using ch::Move;

const int POLICY_PLANES = 73, POLICY_SIZE = 64 * 73;

// encoding_v2.MOVE_LOOKUP, rebuilt from the same geometry.
struct Lookup {
    int16_t t[64][64][6];
    Lookup() {
        for (auto &a : t) for (auto &b : a) for (auto &c : b) c = -1;
        const int qd[8][2] = {{0,1},{1,1},{1,0},{1,-1},{0,-1},{-1,-1},{-1,0},{-1,1}};
        const int kn[8][2] = {{1,2},{2,1},{2,-1},{1,-2},{-1,-2},{-2,-1},{-2,1},{-1,2}};
        for (int f = 0; f < 64; ++f)
            for (int to = 0; to < 64; ++to) {
                if (to == f) continue;
                int df = (to & 7) - (f & 7), dr = (to >> 3) - (f >> 3);
                int plane = -1;
                if ((std::abs(df) == 1 && std::abs(dr) == 2) || (std::abs(df) == 2 && std::abs(dr) == 1)) {
                    for (int i = 0; i < 8; ++i) if (kn[i][0] == df && kn[i][1] == dr) plane = 56 + i;
                } else if (df == 0 || dr == 0 || std::abs(df) == std::abs(dr)) {
                    int dist = std::max(std::abs(df), std::abs(dr));
                    int sf = (df > 0) - (df < 0), sr = (dr > 0) - (dr < 0);
                    for (int i = 0; i < 8; ++i) if (qd[i][0] == sf && qd[i][1] == sr) plane = i * 7 + dist - 1;
                }
                if (plane < 0) continue;
                int index = f * POLICY_PLANES + plane;
                t[f][to][0] = index;
                t[f][to][5] = index;                     // queen promotion
                if ((to >> 3) == 7 && dr == 1 && std::abs(df) <= 1) {
                    const int under[3] = {2, 3, 4};      // knight, bishop, rook
                    for (int slot = 0; slot < 3; ++slot)
                        t[f][to][under[slot]] = f * POLICY_PLANES + 64 + slot * 3 + (df + 1);
                }
            }
    }
};
inline const Lookup &LOOKUP() { static Lookup l; return l; }

// encoding_v2.policy_indices: (moves kept, indices), in the given order.
inline void policy_indices(const Board &b, const std::vector<Move> &moves,
                           std::vector<Move> &kept, std::vector<int> &idx) {
    int flip = b.side == ch::BLACK ? 56 : 0;
    int castle_from = -1;
    if (b.castling) {
        int king = b.king_sq(b.side);
        if ((king ^ flip) == 4) castle_from = 4;
    }
    kept.clear(); idx.clear();
    for (Move m : moves) {
        int from = m.from ^ flip, to = m.to ^ flip;
        if (from == castle_from && (to == 6 || to == 2)) to = to == 6 ? 7 : 0;
        int i = LOOKUP().t[from][to][m.promo];
        if (i >= 0) { kept.push_back(m); idx.push_back(i); }
    }
}

// The same, added to the end of `kept` and `idx` (a batch's positions end
// to end).
inline void policy_indices_append(const Board &b, const std::vector<Move> &moves,
                                  std::vector<Move> &kept, std::vector<int> &idx) {
    const Lookup &lookup = LOOKUP();
    int flip = b.side == ch::BLACK ? 56 : 0;
    int castle_from = -1;
    if (b.castling) {
        int king = b.king_sq(b.side);
        if ((king ^ flip) == 4) castle_from = 4;
    }
    for (Move m : moves) {
        int from = m.from ^ flip, to = m.to ^ flip;
        if (from == castle_from && (to == 6 || to == 2)) to = to == 6 ? 7 : 0;
        int i = lookup.t[from][to][m.promo];
        if (i >= 0) { kept.push_back(m); idx.push_back(i); }
    }
}

// encoding_v2.encode_boards for one board, into a (17, 8, 8) uint8 slice.
inline void encode(const Board &b, uint8_t *x) {
    std::memset(x, 0, 17 * 64);
    bool flip = b.side == ch::BLACK;
    for (int s = 0; s < 64; ++s) {
        int p = b.sq[s];
        if (p < 0) continue;
        int colour = p / 6, type = p % 6;
        int plane = (colour == b.side ? 0 : 6) + type;
        x[plane * 64 + (flip ? s ^ 56 : s)] = 1;
    }
    int r = b.castling;
    if (flip) r = ((r >> 2) & 3) | ((r & 3) << 2);
    for (int bitn = 0; bitn < 4; ++bitn)
        if (r >> bitn & 1) std::memset(x + (12 + bitn) * 64, 1, 64);
    if (b.ep != ch::NO_SQ) x[16 * 64 + (flip ? b.ep ^ 56 : b.ep)] = 1;
}

// The same planes written as float32, for the lanes (which hand them to
// Core ML as they are).
inline void encode_float(const Board &b, float *x) {
    std::memset(x, 0, 17 * 64 * sizeof(float));
    bool flip = b.side == ch::BLACK;
    for (int c = 0; c < 2; ++c)
        for (int type = 0; type < 6; ++type) {
            ch::U64 bb = b.pcs[c][type];
            float *plane = x + ((c == b.side ? 0 : 6) + type) * 64;
            while (bb) { int s = ch::pop_lsb(bb); plane[flip ? s ^ 56 : s] = 1.0f; }
        }
    int r = b.castling;
    if (flip) r = ((r >> 2) & 3) | ((r & 3) << 2);
    for (int bitn = 0; bitn < 4; ++bitn)
        if (r >> bitn & 1) std::fill_n(x + (12 + bitn) * 64, 64, 1.0f);
    if (b.ep != ch::NO_SQ) x[16 * 64 + (flip ? b.ep ^ 56 : b.ep)] = 1.0f;
}

// Softmax over one position's legal-move logits, in place, in plain float32
// (the `fast_softmax` arithmetic: close to torch.softmax, not bit-identical).
inline void softmax_inplace(float *v, int n, double smoothing) {
    if (n <= 0) return;
    float top = -INFINITY, sum = 0.0f;
    for (int i = 0; i < n; ++i) top = std::max(top, v[i]);
    for (int i = 0; i < n; ++i) { v[i] = std::exp(v[i] - top); sum += v[i]; }
    float uniform = (float)(1.0 / (double)n);
    for (int i = 0; i < n; ++i) {
        v[i] /= sum;
        if (smoothing != 0.0) v[i] = (float)((1.0 - smoothing) * v[i] + smoothing * uniform);
    }
}

// A pause inside a busy-wait loop.
inline void cpu_relax() {
#if defined(__aarch64__)
    __asm__ __volatile__("isb");
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

// The CPU cores this process may run on. Under Slurm that is the job's
// allocation (often one), not the machine's count.
inline int usable_cpus() {
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) == 0) return std::max(1, CPU_COUNT(&set));
#endif
    return std::max(1u, std::thread::hardware_concurrency());
}

// Smoothing alone, for priors that are already a softmax.
// Probabilities to softmax(logits / T) given inv = 1 / T: p^inv, renormalised
// (Dec 14, the PolicyTemp option; Lc0's PolicyTemperature).
inline void temper_inplace(float *v, int n, double inv) {
    if (n <= 0) return;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += (v[i] = (float)std::pow((double)v[i], inv));
    if (sum > 0.0) for (int i = 0; i < n; ++i) v[i] = (float)(v[i] / sum);
}

inline void smooth_inplace(float *v, int n, double smoothing) {
    if (n <= 0 || smoothing == 0.0) return;
    float uniform = (float)(1.0 / (double)n);
    for (int i = 0; i < n; ++i) v[i] = (float)((1.0 - smoothing) * v[i] + smoothing * uniform);
}

// Ask macOS to keep the calling thread on the performance cores.
inline void prefer_fast_cores() {
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

// ---------------------------------------------------------------- lanes
//
// A lane is one stream of network calls on one processor, run by its own
// thread: the search hands it a batch and carries on while it computes. The
// Mac has three processors that can run the net at the same time without
// getting in each other's way - the Neural Engine (~8,500 positions/s for
// 12x256), the GPU (~4,200) and the CPU (~1,300) - so three lanes evaluate
// about 1.6x what the Neural Engine does alone. Search::run_lanes (mcts.h)
// is the search that feeds them.

// One batch on its way to a lane and back.
struct EvalJob {
    int n = 0;                         // positions
    std::vector<float> planes;         // n x 17 x 8 x 8
    std::vector<int> idx;              // every position's policy indices, end to end
    std::vector<int> offs{0};          // position i's are idx[offs[i] .. offs[i + 1])
    std::vector<float> priors;         // out: softmax over each position's indices, laid out as idx
    std::vector<float> values;         // out: one per position
    double smoothing = 0.0;
    double temp = 1.0;                 // PolicyTemp (Dec 14): priors = softmax(logits / temp)
    bool failed = false;
    int lane = -1;
    void reset() { n = 0; idx.clear(); offs.assign(1, 0); failed = false; }
};

struct Lane {
    std::string kind;                  // "ane", "gpu", "cpu" (Core ML) or "torch" (libtorch's device)
    int batch = 48;                    // positions a call
    // A torch lane on a CUDA device of its own ("torch@1:48", Dec 9): it runs
    // its own copy of the net there, so two GPUs evaluate batches at once.
    // -1 (plain "torch") is the net's own device and module, as before.
    int cuda = -1;
    torch::Device dev{torch::kCPU};    // set as the lane starts, when it has its own copy
    std::unique_ptr<torch::jit::script::Module> mod;
    void *cml = nullptr;               // Core ML handle
    std::thread thread;
    std::mutex m;
    std::condition_variable cv;
    EvalJob *todo = nullptr;
    std::atomic<bool> has_todo{false};
    bool quit = false;
    std::atomic<bool> ready{false};    // its models are loaded
    std::atomic<bool> dead{false};     // it could not load, or a call failed
    std::string error;
    bool reported = false;             // its failure has been told to the GUI
    bool busy = false;                 // the search's own note: a job is out
    // what it has done, for the speed report
    std::atomic<long long> positions{0}, calls{0};
    std::atomic<double> seconds{0.0};
#ifdef V2CPP_CUDA
    // V2CPP_CUDA_GRAPH=1: the whole forward pass at this lane's batch,
    // recorded once as a CUDA graph and replayed with one launch (Nov 24).
    // A short batch fills the first n rows of g_in; the rest hold old
    // positions, computed and ignored (no row affects another in eval mode).
    std::unique_ptr<at::cuda::CUDAGraph> graph;
    std::optional<c10::cuda::CUDAStream> stream;
    torch::Tensor g_in, g_pol, g_val;
    // V2CPP_AOTI=1 (Dec 14): the net compiled ahead of time by Inductor
    // (export_aoti.py: X.pt2 beside X.ts, fused Triton kernels, fixed batch)
    // runs this lane's passes in place of the TorchScript module.
    std::unique_ptr<torch::inductor::AOTIModelPackageLoader> aoti;
    torch::Tensor a_in;               // the plain (no graph) path's padded input
#endif
};

// Where the network runs. "mps" (the default) is libtorch on the GPU and
// matches the Python engine bit for bit. "ane" is Core ML on the Neural
// Engine: about 2.3x the throughput, in 16-bit, so its numbers are close to
// but not the same as Python's (values within ~0.004 when checked).
struct Net {
    torch::jit::script::Module module;
    torch::Device device{torch::kCPU};
    std::string path;
    std::string backend = "mps";
    void *ane = nullptr;
    bool half = false;             // float16 weights and inputs (CUDA only)
    bool use_graph = false;        // V2CPP_CUDA_GRAPH=1: a CUDA graph per torch lane (V2CPP_CUDA builds)
    bool use_aoti = false;         // V2CPP_AOTI=1: torch lanes run X.pt2 (export_aoti.py) beside X.ts
    // Priors by a plain C++ softmax instead of a torch call per position:
    // much less overhead per leaf, but not bit-identical to the Python
    // engine, so only `v2cpp label` turns it on.
    bool fast_softmax = false;
    // search_v2.evaluate_leaves' other path, the one Python takes on CUDA:
    // the legal moves' logits are picked out and softmaxed on the device,
    // so a few numbers per legal move come back instead of all 4,672 logits
    // per position (~900 KB a batch of 48), and the CPU does none of it. On
    // by default on CUDA only; V2CPP_DEVICE_PRIORS=1 or 0 forces it. Off on
    // MPS, where the CPU softmax is what keeps the engine bit-identical to
    // Python (and the GPU shares the CPU's memory, so there is no copy to save).
    bool device_priors = false;
    int blocks = 12, channels = 256;
    long long step = 0;

    // Lanes (see above). Empty unless the backend names more than the
    // Neural Engine, e.g. "ane+gpu+cpu".
    std::vector<std::unique_ptr<Lane>> lanes;
    std::string lane_spec;             // as started, e.g. "ane:48,gpu:16,gpu:16,cpu:8"
    std::mutex done_m;
    std::condition_variable done_cv;
    std::vector<EvalJob *> done_jobs;
    std::atomic<int> done_count{0};    // jobs finished and not yet collected
    std::atomic<int> lane_events{0};   // counts jobs finished and lanes coming up or failing
    // How long a thread watches for its next piece of work before it sleeps,
    // in microseconds. A lane's next batch follows within a few hundred. The
    // search thread never really sleeps while a search runs (results land
    // every millisecond or two): left to sleep in between, macOS sometimes
    // treats it as a light task and runs it at less than half speed, and
    // the lanes then wait on it (measured: 6.0 us a leaf instead of 2.4,
    // the Neural Engine busy 92% of the time instead of 97%). It costs one
    // core. V2CPP_SPIN_US / V2CPP_SEARCH_SPIN_US in the environment override
    // (0 = sleep at once).
    int spin_us = std::getenv("V2CPP_SPIN_US") ? std::atoi(std::getenv("V2CPP_SPIN_US")) : 300;
    int search_spin_us = std::getenv("V2CPP_SEARCH_SPIN_US") ? std::atoi(std::getenv("V2CPP_SEARCH_SPIN_US")) : 20000;

    Net() = default;
    Net(const Net &) = delete;
    Net &operator=(const Net &) = delete;
    ~Net() { stop_lanes(); }

    bool parallel() const { return !lanes.empty(); }
    bool coreml_lanes() const {
        for (auto &l : lanes) if (l->kind != "torch") return true;
        return false;
    }

    std::string device_name() const {
        if (!lanes.empty()) return "lanes " + lane_spec;
        if (ane) return "ane (Neural Engine, Core ML)";
        if (device.is_cuda()) return half ? "cuda (float16)" : "cuda (float32)";
        return device.is_mps() ? "mps" : "cpu";
    }

    // p is the TorchScript file (X.ts); the ane backend also needs the
    // Core ML folder from export_coreml.py (X.coreml) beside it.
    void load(const std::string &p, const std::string &want_backend = "mps") {
        std::unordered_map<std::string, std::string> extra{{"meta.json", ""}};
        stop_lanes();
        module = torch::jit::load(p, torch::kCPU, extra);
        backend = want_backend;
#ifdef __APPLE__
        if (ane) { cml_free(ane); }
#endif
        ane = nullptr;
        std::string spec = lanes_for(backend);
        bool torch_lane = spec.find("torch") != std::string::npos;
        if (!spec.empty() && !torch_lane) {
            // Core ML lanes: the search runs through Search::run_lanes
            start_lanes(spec, coreml_dir(p));
        } else if (backend == "ane") {
#ifdef __APPLE__
            const int sizes[] = {1, 8, 16, 32, 48};
            char err[512] = {0};
            ane = ane_load(coreml_dir(p).c_str(), sizes, 5, err, sizeof err);
            if (!ane) throw std::runtime_error(std::string("Neural Engine backend: ") + err
                                               + " (run export_coreml.py --ckpt for this net)");
#else
            throw std::runtime_error("the ane backend needs macOS");
#endif
        } else {
            // search_v2.pick_device: CUDA, then MPS, then CPU
            if (at::hasCUDA()) device = torch::Device(torch::kCUDA);
            else if (at::hasMPS()) device = torch::Device(torch::kMPS);
            else device = torch::Device(torch::kCPU);
            module.to(device);
            // On CUDA the net runs in float16, as the Python engine's
            // autocast does there: the A4000's tensor cores only work in 16
            // bits, and in float32 the GPU is the bottleneck (~10k positions/s
            // with 12x256, its full float32 rate). V2CPP_FP32=1 keeps float32.
            half = device.is_cuda() && !std::getenv("V2CPP_FP32");
            // let cuDNN time its algorithms once per batch shape and keep
            // the fastest, as train_v2.py does
            if (device.is_cuda()) at::globalContext().setBenchmarkCuDNN(true);
            // Only floating-point tensors go to float16. Module::to(kHalf)
            // converts every parameter and buffer, integer ones too, and
            // the transformer (cf6m) keeps its move and relative-position
            // index tables as int64 buffers: as float16 they fail as
            // indices (Nov 23). The CNNs have only float tensors, so for
            // them this is exactly what module.to(kHalf) did.
            if (half) to_half(module);
            // On CUDA the engine is not bit-identical to Python anyway
            // (float16 there, and other kernels), so take the cheap softmax:
            // a torch call per leaf is several microseconds of the one
            // thread the search has. MPS and the CPU keep torch.softmax and
            // stay identical. V2CPP_TORCH_SOFTMAX=1 keeps it on CUDA too.
            fast_softmax = device.is_cuda() && !std::getenv("V2CPP_TORCH_SOFTMAX");
            device_priors = device.is_cuda();
            if (const char *env = std::getenv("V2CPP_DEVICE_PRIORS")) device_priors = std::atoi(env) != 0;
            // The transformer spends most of a pass launching ~240 small
            // kernels (11.4 ms a pass at batch 48, 4.5 ms of it GPU work);
            // a graph replays them with one launch. Off by default.
            const char *g = std::getenv("V2CPP_CUDA_GRAPH");
            use_graph = device.is_cuda() && g && std::atoi(g) != 0;
            const char *ao = std::getenv("V2CPP_AOTI");
            use_aoti = device.is_cuda() && ao && std::atoi(ao) != 0;
        }
        module.eval();
        path = p;
        if (torch_lane) start_lanes(spec, coreml_dir(p));
        const std::string &meta = extra["meta.json"];
        auto field = [&](const std::string &name, long long dflt) {
            size_t at = meta.find("\"" + name + "\":");
            if (at == std::string::npos) return dflt;
            return std::atoll(meta.c_str() + at + name.size() + 3);
        };
        blocks = (int)field("blocks", 12);
        channels = (int)field("channels", 256);
        step = field("step", 0);
    }

    static void to_half(torch::jit::script::Module &m) {
        for (auto t : m.parameters())
            if (t.is_floating_point()) t.set_data(t.to(torch::kHalf));
        for (auto t : m.buffers())
            if (t.is_floating_point()) t.set_data(t.to(torch::kHalf));
    }

    // A torch lane's module and device: its own copy on another GPU, or the net's.
    torch::jit::script::Module &mod_of(Lane *l) { return l && l->mod ? *l->mod : module; }
#ifdef V2CPP_CUDA
    torch::Device dev_of(const Lane *l) const { return l && (l->mod || l->aoti) ? l->dev : device; }
#else
    torch::Device dev_of(const Lane *l) const { return l && l->mod ? l->dev : device; }
#endif

    // A "torch@N" lane on a GPU other than the net's gets its own copy of the
    // net there, prepared as load() prepares the first (float16 where that is).
    static std::string aoti_path(const std::string &p) {
        return p.size() > 3 && p.substr(p.size() - 3) == ".ts" ? p.substr(0, p.size() - 3) + ".pt2" : p + ".pt2";
    }

    void setup_torch_lane(Lane *l) {
#ifdef V2CPP_CUDA
        if (use_aoti) {
            int idx = l->cuda >= 0 ? l->cuda : (device.has_index() ? device.index() : 0);
            torch::Device dv(torch::kCUDA, (c10::DeviceIndex)idx);
            c10::cuda::CUDAGuard dg(dv);
            l->aoti = std::make_unique<torch::inductor::AOTIModelPackageLoader>(
                aoti_path(path), "model", false, 1, (c10::DeviceIndex)idx);
            l->dev = dv;
            l->a_in = torch::zeros({l->batch, 17, 8, 8}, torch::TensorOptions().device(dv).dtype(torch::kHalf));
            return;
        }
#endif
        if (l->cuda < 0) return;
        if (!device.is_cuda())
            throw std::runtime_error("lane torch@" + std::to_string(l->cuda) + " needs CUDA");
        int home = device.has_index() ? device.index() : 0;
        if (l->cuda == home) return;                  // the net's own GPU: share its module
        l->dev = torch::Device(torch::kCUDA, (c10::DeviceIndex)l->cuda);
#ifdef V2CPP_CUDA
        c10::cuda::CUDAGuard dg(l->dev);
#endif
        auto m = std::make_unique<torch::jit::script::Module>(torch::jit::load(path, torch::kCPU));
        m->to(l->dev);
        if (half) to_half(*m);
        m->eval();
        l->mod = std::move(m);
    }

    static std::string coreml_dir(const std::string &p) {
        return p.size() > 3 && p.substr(p.size() - 3) == ".ts"
                   ? p.substr(0, p.size() - 3) + ".coreml" : p + ".coreml";
    }

    // The lanes a backend name stands for; "" for the one-call-at-a-time
    // backends (mps, ane), which keep the search identical to before.
    //   ane+gpu       Neural Engine and GPU
    //   ane+gpu+cpu   and the CPU cores as well (alias: all)
    //   torch         one lane on libtorch's device (see below)
    //   torch+torch   two lanes on it
    //   lanes:SPEC    spelled out, e.g. lanes:ane:48,gpu:16,gpu:16
    // A lane is kind:batch. ane, gpu and cpu are Core ML (macOS); torch is
    // libtorch on its usual device (CUDA, else MPS, else the CPU), for any
    // machine. "torch" is the same network calls as "mps" under the lanes'
    // search (cache hits cost no batch slot, the tree is kept between
    // moves); with one lane it is deterministic. "torch+torch" keeps two
    // batches going on the one GPU while the search collects the next. The
    // Batch option sets a torch lane's batch size. Not yet tried on CUDA.
    // V2CPP_LANES in the environment replaces the spec of any lane backend.
    static std::string lanes_for(const std::string &backend) {
        std::string spec;
        if (backend == "ane+gpu") spec = "ane:48,gpu:16,gpu:16";
        else if (backend == "ane+gpu+cpu" || backend == "all") spec = "ane:48,gpu:16,gpu:16,cpu:8";
        else if (backend == "torch") spec = "torch:48";
        else if (backend == "torch+torch") spec = "torch:48,torch:48";
        // two GPUs, one lane each (Dec 9); cuda2x2: two lanes on each
        else if (backend == "cuda2") spec = "torch@0:48,torch@1:48";
        else if (backend == "cuda2x2") spec = "torch@0:48,torch@1:48,torch@0:48,torch@1:48";
        else if (backend.rfind("lanes:", 0) == 0) spec = backend.substr(6);
        if (!spec.empty())
            if (const char *env = std::getenv("V2CPP_LANES")) spec = env;
        return spec;
    }
    static bool known_backend(const std::string &b) {
        return b == "mps" || b == "ane" || !lanes_for(b).empty();
    }

    // Start one thread per lane in `spec` ("kind:batch,kind:batch,..."). The
    // first lane's models are loaded before this returns (and a failure
    // there is an error); the others load in their own threads and join in
    // when ready, so the engine is ready as fast as before.
    void start_lanes(const std::string &spec, const std::string &dir) {
        lane_spec = spec;
        size_t at = 0;
        while (at < spec.size()) {
            size_t comma = spec.find(',', at);
            std::string part = spec.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
            at = comma == std::string::npos ? spec.size() : comma + 1;
            if (part.empty()) continue;
            size_t colon = part.find(':');
            auto lane = std::make_unique<Lane>();
            lane->kind = part.substr(0, colon);
            if (lane->kind.rfind("torch@", 0) == 0) {      // torch@N: on CUDA device N
                lane->cuda = std::atoi(lane->kind.c_str() + 6);
                lane->kind = "torch";
            }
            lane->batch = colon == std::string::npos ? 48 : std::atoi(part.c_str() + colon + 1);
            bool torch_kind = lane->kind == "torch";
            // Core ML models come in fixed sizes up to 48; libtorch takes any
            lane->batch = std::max(1, std::min(torch_kind ? 512 : 48, lane->batch));
            if (lane->kind != "ane" && lane->kind != "gpu" && lane->kind != "cpu" && !torch_kind) {
                lanes.clear();
                throw std::runtime_error("unknown lane '" + part + "' (ane, gpu, cpu or torch, e.g. ane:48,gpu:16)");
            }
#ifndef __APPLE__
            if (!torch_kind) {
                lanes.clear();
                throw std::runtime_error("lane '" + part + "' needs macOS (Core ML); use torch lanes here");
            }
#endif
            lanes.push_back(std::move(lane));
        }
        if (lanes.empty()) throw std::runtime_error("no lanes in '" + spec + "'");
        // Watching for work instead of sleeping needs a core to spare for
        // every thread that does it. Without one (a one-CPU Slurm job) the
        // watcher would only take the core from the thread it waits for.
        if (usable_cpus() < (int)lanes.size() + 2) {
            if (!std::getenv("V2CPP_SPIN_US")) spin_us = 0;
            if (!std::getenv("V2CPP_SEARCH_SPIN_US")) search_spin_us = 0;
        }
        for (size_t i = 0; i < lanes.size(); ++i) {
            Lane *l = lanes[i].get();
            int id = (int)i;
            l->thread = std::thread([this, l, id, dir] { lane_main(l, id, dir); });
        }
        // wait for the first lane only
        Lane *l0 = lanes[0].get();
        while (!l0->ready && !l0->dead) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (l0->dead) {
            std::string e = l0->error;
            stop_lanes();
            throw std::runtime_error("lane " + lane_spec + ": " + e
                                     + " (run export_coreml.py --ckpt for this net)");
        }
    }

    void stop_lanes() {
        for (auto &l : lanes) {
            { std::lock_guard<std::mutex> g(l->m); l->quit = true; }
            l->cv.notify_all();
        }
        for (auto &l : lanes) if (l->thread.joinable()) l->thread.join();
#ifdef __APPLE__
        for (auto &l : lanes) if (l->cml) cml_free(l->cml);
#endif
        lanes.clear();
        std::lock_guard<std::mutex> g(done_m);
        done_jobs.clear();
        done_count = 0;
    }

    // The device path of search_v2.evaluate_leaves: gather each board's
    // legal-move logits (padded to the longest row; padding gets -inf),
    // softmax them there, and bring priors and values back in one small
    // tensor. Board i's indices are idx[offs[i] .. offs[i + 1]); its priors
    // go to the same places in priors_out.
    void priors_on_device(const torch::Tensor &logits, const torch::Tensor &vals, int n,
                          const int *idx, const int *offs, float *priors_out, float *values_out,
                          const Lane *l = nullptr) {
        torch::Device dv = dev_of(l);
        int width = 1;
        for (int i = 0; i < n; ++i) width = std::max(width, offs[i + 1] - offs[i]);
        std::vector<int64_t> index((size_t)n * width, 0);
        std::vector<float> pad((size_t)n * width, 0.0f);          // 0 for a move, -inf for padding
        for (int i = 0; i < n; ++i) {
            int count = offs[i + 1] - offs[i];
            for (int k = 0; k < count; ++k) index[(size_t)i * width + k] = idx[offs[i] + k];
            for (int k = count; k < width; ++k) pad[(size_t)i * width + k] = -INFINITY;
        }
        auto index_t = torch::from_blob(index.data(), {n, width}, torch::kLong).to(dv);
        auto pad_t = torch::from_blob(pad.data(), {n, width}, torch::kFloat).to(dv);
        auto picked = logits.gather(1, index_t).to(torch::kFloat) + pad_t;
        auto rows = torch::cat({vals.to(torch::kFloat).reshape({n, 1}), torch::softmax(picked, 1)}, 1)
                        .cpu().contiguous();
        const float *R = rows.data_ptr<float>();
        for (int i = 0; i < n; ++i) {
            const float *row = R + (size_t)i * (width + 1);
            values_out[i] = row[0];
            std::copy(row + 1, row + 1 + (offs[i + 1] - offs[i]), priors_out + offs[i]);
        }
    }

    // One batch through libtorch on this net's device, for a "torch" lane:
    // the values, and either the legal moves' logits (as cml_predict_gather
    // gives; false is returned) or, with device_priors, their softmax (true).
#ifdef V2CPP_CUDA
    // Record lane l's CUDA graph: warm up on a stream of its own (kernel
    // choices, TorchScript's optimisation of the graph), then capture one
    // pass at the lane's batch. One capture at a time; thread-local capture
    // mode, so other lanes may keep running meanwhile.
    void capture_graph(Lane *l) {
        static std::mutex capture_m;
        std::lock_guard<std::mutex> lock(capture_m);
        torch::NoGradGuard no_grad;
        torch::Device dv = dev_of(l);
        auto &m = mod_of(l);
        std::optional<c10::cuda::CUDAGuard> dg;      // a lane on another GPU: make it current
        if (l->mod || l->aoti) dg.emplace(dv);
        l->stream = c10::cuda::getStreamFromPool(false, dv.index());
        c10::cuda::CUDAStreamGuard sg(*l->stream);
        l->g_in = torch::zeros({l->batch, 17, 8, 8},
                               torch::TensorOptions().device(dv).dtype(half ? torch::kHalf : torch::kFloat));
        if (l->aoti) {
            // AOTInductor's runner makes calls a strict capture refuses
            // (found Dec 14, aoti_graph.py); relaxed capture records it fine
            for (int i = 0; i < 3; ++i) l->aoti->run({l->g_in});
            l->stream->synchronize();
            auto graph = std::make_unique<at::cuda::CUDAGraph>();
            graph->capture_begin({0, 0}, cudaStreamCaptureModeRelaxed);
            auto out = l->aoti->run({l->g_in});
            graph->capture_end();
            l->g_pol = out.at(0);
            l->g_val = out.at(1);
            graph->replay();
            l->stream->synchronize();
            l->graph = std::move(graph);
            return;
        }
        for (int i = 0; i < 3; ++i) m.forward({l->g_in});
        l->stream->synchronize();
        auto graph = std::make_unique<at::cuda::CUDAGraph>();
        graph->capture_begin({0, 0}, cudaStreamCaptureModeThreadLocal);
        auto out = m.forward({l->g_in}).toTuple();
        graph->capture_end();
        l->g_pol = out->elements()[0].toTensor();
        l->g_val = out->elements()[1].toTensor();
        graph->replay();
        l->stream->synchronize();
        l->graph = std::move(graph);
    }
#endif

    bool torch_predict(EvalJob *job, Lane *l = nullptr) {
        torch::NoGradGuard no_grad;
        int n = job->n;
        torch::Tensor pol, val;
        torch::Device dv = dev_of(l);
        auto &m = mod_of(l);
#ifdef V2CPP_CUDA
        std::optional<c10::cuda::CUDAGuard> dg;      // a lane on another GPU: make it current
        if (l && (l->mod || l->aoti)) dg.emplace(dv);
        // everything below runs on the graph's stream when there is one
        std::optional<c10::cuda::CUDAStreamGuard> sg;
        if (l && l->graph && n <= l->batch) {
            sg.emplace(*l->stream);
            auto x = torch::from_blob(job->planes.data(), {n, 17, 8, 8}, torch::kFloat).to(dv);
            l->g_in.narrow(0, 0, n).copy_(x);
            l->graph->replay();
            pol = l->g_pol.narrow(0, 0, n);
            val = l->g_val.narrow(0, 0, n);
        } else
#endif
#ifdef V2CPP_CUDA
        if (l && l->aoti) {
            // no graph: the package's fixed batch, padded
            if (n > l->batch) throw std::runtime_error("batch larger than the compiled net's");
            auto x = torch::from_blob(job->planes.data(), {n, 17, 8, 8}, torch::kFloat).to(dv);
            l->a_in.narrow(0, 0, n).copy_(x);
            auto out = l->aoti->run({l->a_in});
            pol = out.at(0).narrow(0, 0, n);
            val = out.at(1).narrow(0, 0, n);
        } else
#endif
        {
            auto x = torch::from_blob(job->planes.data(), {n, 17, 8, 8}, torch::kFloat).to(dv);
            if (half) x = x.to(torch::kHalf);
            auto out = m.forward({x}).toTuple();
            pol = out->elements()[0].toTensor();
            val = out->elements()[1].toTensor();
        }
        if (device_priors) {
            priors_on_device(pol, val, n,
                             job->idx.data(), job->offs.data(), job->priors.data(), job->values.data(), l);
            return true;
        }
        auto logits = pol.to(torch::kFloat).cpu().contiguous();
        auto vals = val.to(torch::kFloat).cpu().reshape({-1}).contiguous();
        const float *L = logits.data_ptr<float>(), *V = vals.data_ptr<float>();
        for (int i = 0; i < n; ++i)
            for (int k = job->offs[i]; k < job->offs[i + 1]; ++k)
                job->priors[k] = L[(size_t)i * POLICY_SIZE + job->idx[k]];
        std::copy(V, V + n, job->values.begin());
        return false;
    }

    void lane_main(Lane *l, int id, std::string dir) {
        prefer_fast_cores();
        bool torch_kind = l->kind == "torch";
        {
            bool ok = torch_kind;
            if (torch_kind) {
                try { setup_torch_lane(l); }
                catch (std::exception &e) { l->error = e.what(); ok = false; }
            }
#ifdef V2CPP_CUDA
            if (ok && torch_kind && use_graph) {
                try { capture_graph(l); }
                catch (std::exception &e) {   // fall back to plain calls
                    l->graph.reset();
                    std::cerr << "v2cpp: no CUDA graph for this lane: " << e.what() << std::endl;
                }
            }
#endif
#ifdef __APPLE__
            if (!torch_kind) {
                // the models this lane can be asked for: every size up to its batch
                const int all[] = {1, 8, 16, 32, 48};
                std::vector<int> sizes;
                for (int b : all) if (b <= l->batch) sizes.push_back(b);
                if (sizes.empty() || sizes.back() != l->batch) {
                    // a batch between two exported sizes runs on the next one up
                    for (int b : all) if (b > l->batch) { sizes.push_back(b); break; }
                }
                char err[512] = {0};
                int units = l->kind == "gpu" ? CML_GPU : l->kind == "cpu" ? CML_CPU : CML_ANE;
                l->cml = cml_load(dir.c_str(), sizes.data(), (int)sizes.size(), units, err, sizeof err);
                if (!l->cml) l->error = err;
                ok = l->cml != nullptr;
            }
#endif
            {
                std::lock_guard<std::mutex> g(done_m);
                if (ok) l->ready = true; else l->dead = true;
                ++lane_events;
            }
            done_cv.notify_all();          // a search waiting for a free lane can use this one now
            if (!ok) return;
        }
        for (;;) {
            EvalJob *job;
            {
                // The next batch usually follows within a fraction of a
                // millisecond: watch for it briefly before going to sleep,
                // since waking a sleeping thread costs more than that.
                auto spin_until = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us);
                while (!l->has_todo.load(std::memory_order_acquire)
                       && std::chrono::steady_clock::now() < spin_until)
                    for (int k = 0; k < 16; ++k) cpu_relax();
                std::unique_lock<std::mutex> lk(l->m);
                l->cv.wait(lk, [&] { return l->quit || l->todo; });
                if (l->quit) return;
                job = l->todo;
                l->todo = nullptr;
                l->has_todo.store(false, std::memory_order_release);
            }
            auto t0 = std::chrono::steady_clock::now();
            job->priors.resize(job->idx.size());
            job->values.resize(job->n);
            int rc = 0;
            bool softmaxed = false;
            if (torch_kind) {
                try { softmaxed = torch_predict(job, l); }
                catch (std::exception &e) { rc = 1; l->error = e.what(); }
            } else {
#ifdef __APPLE__
                rc = cml_predict_gather(l->cml, job->planes.data(), job->n, job->idx.data(),
                                        job->offs.data(), job->priors.data(), job->values.data());
                if (rc) l->error = "a Core ML prediction failed";
#endif
            }
            if (rc) { job->failed = true; l->dead = true; }
            else
                for (int i = 0; i < job->n; ++i) {
                    float *p = job->priors.data() + job->offs[i];
                    int count = job->offs[i + 1] - job->offs[i];
                    if (softmaxed) {
                        if (job->temp != 1.0) temper_inplace(p, count, 1.0 / job->temp);
                        smooth_inplace(p, count, job->smoothing);
                    } else {
                        if (job->temp != 1.0) for (int k = 0; k < count; ++k) p[k] = (float)(p[k] / job->temp);
                        softmax_inplace(p, count, job->smoothing);
                    }
                }
            l->seconds = l->seconds + std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            l->positions += job->n;
            l->calls += 1;
            {
                std::lock_guard<std::mutex> g(done_m);
                done_jobs.push_back(job);
                ++done_count;
                ++lane_events;
            }
            done_cv.notify_all();
        }
    }

    // Hand a batch to a lane (which must not be busy). The job must stay
    // alive until collect() returns it.
    void submit(int lane, EvalJob *job) {
        Lane *l = lanes[lane].get();
        job->lane = lane;
        l->busy = true;
        { std::lock_guard<std::mutex> g(l->m); l->todo = job; l->has_todo.store(true, std::memory_order_release); }
        l->cv.notify_one();
    }

    // The batches finished since the last call. With `block`, waits until
    // there is at least one, or until something else has happened to a lane
    // (one finished loading, one failed) since the caller read lane_events
    // as `seen`.
    void collect(std::vector<EvalJob *> &out, bool block, int seen = 0) {
        out.clear();
        if (!block && done_count.load(std::memory_order_relaxed) == 0) return;
        if (block && search_spin_us > 0) {
            // a result is always close: look for it rather than sleep
            auto spin_until = std::chrono::steady_clock::now() + std::chrono::microseconds(search_spin_us);
            while (done_count.load(std::memory_order_relaxed) == 0 && lane_events.load() == seen
                   && std::chrono::steady_clock::now() < spin_until)
                for (int k = 0; k < 16; ++k) cpu_relax();
        }
        std::unique_lock<std::mutex> lk(done_m);
        if (block)
            done_cv.wait(lk, [&] { return !done_jobs.empty() || lane_events.load() != seen; });
        out.swap(done_jobs);
        done_count = 0;
        lk.unlock();
        for (EvalJob *j : out) lanes[j->lane]->busy = false;
    }

    // Wait until a lane has come up, or every lane has failed (Nov 27). Lanes load
    // in their own threads, and a CUDA graph capture or a Core ML compile takes
    // seconds, so a search started straight after loading found no lane ready and
    // returned 0 nodes (bestmove g1h3), once per fresh engine.
    bool wait_ready(double seconds = 180.0) {
        std::unique_lock<std::mutex> lk(done_m);
        done_cv.wait_for(lk, std::chrono::duration<double>(seconds), [&] {
            if (ready_lanes() > 0) return true;
            for (auto &l : lanes) if (!l->dead) return false;
            return true;
        });
        return ready_lanes() > 0;
    }

    int ready_lanes() const {
        int n = 0;
        for (auto &l : lanes) if (l->ready && !l->dead) ++n;
        return n;
    }

    // A lane that can take a batch now, fastest kind first (the order they
    // were listed in); -1 if all are busy or still loading.
    int free_lane() const {
        for (size_t i = 0; i < lanes.size(); ++i)
            if (lanes[i]->ready && !lanes[i]->dead && !lanes[i]->busy) return (int)i;
        return -1;
    }

    // search_v2.evaluate_leaves (CPU-priors path): priors over each board's
    // listed policy indices, and the value of each board.
    double net_seconds = 0.0;      // time spent in evaluate(), for profiling

    void evaluate(const std::vector<const Board *> &boards,
                  const std::vector<std::vector<int>> &index_rows,
                  double smoothing,
                  std::vector<std::vector<float>> &priors,
                  std::vector<double> &values) {
        if (parallel())
            throw std::runtime_error("this command needs --backend mps or ane (backend "
                                     + backend + " runs lanes)");
        torch::NoGradGuard no_grad;
        auto t0 = std::chrono::steady_clock::now();
        int n = (int)boards.size();
        std::vector<uint8_t> planes((size_t)n * 17 * 64);
        for (int i = 0; i < n; ++i) encode(*boards[i], planes.data() + (size_t)i * 17 * 64);
        torch::Tensor logits, vals;
        std::vector<float> ane_logits, ane_vals;
        const float *L, *V;
        if (ane) {
#ifdef __APPLE__
            std::vector<float> xf(planes.begin(), planes.end());
            ane_logits.resize((size_t)n * POLICY_SIZE);
            ane_vals.resize(n);
            if (ane_predict(ane, xf.data(), n, ane_logits.data(), ane_vals.data()))
                throw std::runtime_error("Neural Engine prediction failed");
#endif
            L = ane_logits.data();
            V = ane_vals.data();
        } else {
            auto x = torch::from_blob(planes.data(), {n, 17, 8, 8}, torch::kUInt8)
                         .to(device).to(half ? torch::kHalf : torch::kFloat);
            auto out = module.forward({x}).toTuple();
            if (device_priors) {
                std::vector<int> idx, offs{0};
                for (const auto &row : index_rows) {
                    idx.insert(idx.end(), row.begin(), row.end());
                    offs.push_back((int)idx.size());
                }
                std::vector<float> flat(idx.size()), v(n);
                priors_on_device(out->elements()[0].toTensor(), out->elements()[1].toTensor(), n,
                                 idx.data(), offs.data(), flat.data(), v.data());
                priors.assign(n, {});
                values.assign(n, 0.0);
                for (int i = 0; i < n; ++i) {
                    priors[i].assign(flat.begin() + offs[i], flat.begin() + offs[i + 1]);
                    smooth_inplace(priors[i].data(), (int)priors[i].size(), smoothing);
                    values[i] = (double)v[i];
                }
                net_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                return;
            }
            logits = out->elements()[0].toTensor().to(torch::kFloat).cpu().contiguous();
            vals = out->elements()[1].toTensor().to(torch::kFloat).cpu().reshape({-1}).contiguous();
            L = logits.data_ptr<float>();
            V = vals.data_ptr<float>();
        }
        priors.assign(n, {});
        values.assign(n, 0.0);
        for (int i = 0; i < n; ++i) {
            const auto &idx = index_rows[i];
            std::vector<float> picked(idx.size());
            for (size_t k = 0; k < idx.size(); ++k) picked[k] = L[(size_t)i * POLICY_SIZE + idx[k]];
            if (fast_softmax) {
                float top = -INFINITY, sum = 0.0f;
                for (float v : picked) top = std::max(top, v);
                for (float &v : picked) { v = std::exp(v - top); sum += v; }
                float uniform = idx.empty() ? 0.0f : (float)(1.0 / (double)idx.size());
                for (float &v : picked) {
                    v /= sum;
                    if (smoothing != 0.0) v = (float)((1.0 - smoothing) * v + smoothing * uniform);
                }
                priors[i] = std::move(picked);
                values[i] = (double)V[i];
                continue;
            }
            auto t = torch::from_blob(picked.data(), {(long)picked.size()}, torch::kFloat);
            auto p = torch::softmax(t, 0);
            if (smoothing != 0.0)
                p = (1.0 - smoothing) * p + smoothing * (1.0 / (double)idx.size());
            p = p.contiguous();
            priors[i].assign(p.data_ptr<float>(), p.data_ptr<float>() + idx.size());
            values[i] = (double)V[i];
        }
        net_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
};

}  // namespace v2
