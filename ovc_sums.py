# ovc_sums.py LOG...: pooled diagnostics from ovc_diag runs (Dec 14). For each
# predictor: R2 of err against the prediction as used (shrink 1), and at the
# best shrink c* = sum(e p) / sum(p^2) (the lambda the data would choose).
import re, sys
for path in sys.argv[1:]:
    S = dict(n=0.0, ee=0.0, ef=0.0, ff=0.0, eb=0.0, bb=0.0, bf=0.0)
    for l in open(path):
        m = re.search(r"ovcsums: n (\S+) ee (\S+) ef (\S+) ff (\S+) eb (\S+) bb (\S+)(?: bf (\S+))?", l)
        if m:
            for k, v in zip(list(S), m.groups()):
                S[k] += float(v or 0)
    if not S["n"]:
        print(path, "no ovcsums"); continue
    out = [f"{path}: {S['n']:.0f} matured nodes, rms err {(S['ee'] / S['n']) ** 0.5:.4f}"]
    for name, ep, pp in (("feat", S["ef"], S["ff"]), ("bucket", S["eb"], S["bb"])):
        r1 = 1 - (S["ee"] - 2 * ep + pp) / S["ee"]
        c = ep / pp if pp else 0.0
        rc = (ep * ep / pp) / S["ee"] if pp else 0.0
        out.append(f"{name}: R2 at shrink 1 {r1:+.4f}, best shrink {c:.3f} -> R2 {rc:+.4f}")
    if S["bf"]:
        # the best blend a * pred_b + b * pred_f: solve the 2 x 2 normal equations
        a11, a12, a22, b1, b2 = S["bb"], S["bf"], S["ff"], S["eb"], S["ef"]
        det = a11 * a22 - a12 * a12
        if det > 0:
            a = (b1 * a22 - b2 * a12) / det; b = (a11 * b2 - a12 * b1) / det
            out.append(f"blend {a:.3f} x bucket + {b:.3f} x feat -> R2 {(a * b1 + b * b2) / S['ee']:+.4f}")
    print("; ".join(out))
