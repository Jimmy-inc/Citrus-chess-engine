p = "abengine_conv/nsearch.h"
s = open(p).read()
old = "    static int evaluate(const Net &n, const Acc &a, const Board &b) { return cnnue::evaluate(n, a, b); }\n};\nconst int EVAL_LIMIT"
new = """    // Conversion patch (gap tests, Nov 19): past the net's plateau, more material
    // scores higher; every score shrinks toward a draw as the fifty-move counter grows.
    static int evaluate(const Net &n, const Acc &a, const Board &b) {
        int v = cnnue::evaluate(n, a, b);
        static const int PV[5] = {100, 320, 330, 500, 900};
        int m = 0;
        for (int t = 0; t < 5; ++t)
            m += PV[t] * (ch::popcount(b.pcs[b.side][t]) - ch::popcount(b.pcs[b.side ^ 1][t]));
        if (std::abs(v) > 300 && (long long)m * v > 0) v += m / 4;
        return v * (200 - std::min(b.halfmove, 100)) / 200;
    }
};
const int EVAL_LIMIT"""
assert s.count(old) == 1
open(p, "w").write(s.replace(old, new))
print("patched")
