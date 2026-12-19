// npt_featdump BINPACK [MAX]: the reference for src/bin/featdump.rs.
// Compiles nnue-pytorch's own feature code (data_loader/cpp/
// training_data_loader.cpp, included at build time, not copied here) and
// prints every position's features, both perspectives, sorted, as
//     <position> <s|n> <K|T|P> idx idx ...
// Build (NPT = an nnue-pytorch checkout):
//   g++ -std=c++20 -O2 -march=native -I$NPT/data_loader/cpp \
//       -DNPT_SRC="\"$NPT/data_loader/cpp/training_data_loader.cpp\"" \
//       ref/npt_featdump.cpp -o npt_featdump -lpthread
#include NPT_SRC

#include <algorithm>
#include <cstdio>
#include <vector>

template <typename T>
static void dump(std::FILE* out, long n, char persp, char block,
                 const TrainingDataEntry& e, Color c) {
    std::vector<int> buf(T::MAX_ACTIVE_FEATURES + 16);
    auto [k, inputs] = T::fill_features_sparse(e, buf.data(), c);
    std::sort(buf.begin(), buf.begin() + k);
    std::fprintf(out, "%ld %c %c", n, persp, block);
    for (int i = 0; i < k; ++i) std::fprintf(out, " %d", buf[i]);
    std::fprintf(out, "\n");
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: npt_featdump BINPACK [MAX]\n"); return 1; }
    long max = argc > 2 ? std::atol(argv[2]) : -1;
    binpack::CompressedTrainingDataEntryReader reader(argv[1]);
    long n = 0;
    while (reader.hasNext() && n != max) {
        TrainingDataEntry e = reader.next();
        Color stm = e.pos.sideToMove();
        Color both[2] = {stm, !stm};
        const char tag[2] = {'s', 'n'};
        for (int p = 0; p < 2; ++p) {
            dump<K32H3>(stdout, n, tag[p], 'K', e, both[p]);
            dump<FullThreats>(stdout, n, tag[p], 'T', e, both[p]);
            dump<PP_3Wide>(stdout, n, tag[p], 'P', e, both[p]);
        }
        ++n;
    }
    std::fprintf(stderr, "%ld positions\n", n);
}
