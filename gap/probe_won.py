"""J2: static probe of won positions. No search anywhere. Run from ~/chessbot on a GPU node.

Nets: c1-sb400 (ceval), l12wk_cos and mix_best (value + policy), Stockfish 19 static eval.
Every score is taken from the attacker's point of view (the side with the TB win).

  curve     random 3-5 piece endgames, Syzygy WDL: median eval by class for wins and
            draws, and win-vs-draw AUC (pooled, and inside classes that have both)
  signal    TB wins, attacker to move: one random progressing child (mate, a winning
            zeroing move, or minimal DTZ) against one random winning child that does
            not progress (DTZ at least 4 plies worse). d = eval(progress) - eval(other).
            Reports P(d > 0) (ties count half), the tie rate, and mean(d) / sd(d):
            all unitless, so the nets' different scales cancel.
  greedy    the child each value head scores best (1-ply, mate in 1 first): does it
            keep the win, does it progress? Policy top-1 the same way for the CNNs.
  pairs     positions 10 plies apart in l12wk's own conversions: is the later one
            scored higher? (biased toward l12wk, whose search chose those moves)"""
import chess, chess.syzygy, json, math, random, re, subprocess, sys, statistics as st
import numpy as np, torch
sys.path.insert(0, '.')
import search_v2
from encoding_v2 import policy_indices

TB = chess.syzygy.open_tablebase('data/syzygy_probe')
random.seed(1)
CLASSES = [('KQ', 'K'), ('KR', 'K'), ('KP', 'K'), ('KB', 'K'), ('KN', 'K'), ('KNN', 'K'), ('KBN', 'K'),
           ('KQ', 'KR'), ('KR', 'KB'), ('KR', 'KN'), ('KRP', 'KR'), ('KBP', 'KB')]
PER_CLASS = 300

def random_position(w, b):
    while True:
        board = chess.Board(None); used = set()
        for colour, pieces in ((chess.WHITE, w), (chess.BLACK, b)):
            for ch in pieces:
                pt = chess.Piece.from_symbol(ch).piece_type
                while True:
                    sq = random.randrange(64)
                    if sq in used or (pt == chess.PAWN and chess.square_rank(sq) in (0, 7)): continue
                    break
                used.add(sq); board.set_piece_at(sq, chess.Piece(pt, colour))
        board.turn = chess.WHITE
        if board.is_valid() and not (board.is_checkmate() or board.is_stalemate()): return board

def wdl(board):
    if board.is_checkmate(): return -2
    if board.is_insufficient_material() or board.is_stalemate(): return 0
    try: return TB.probe_wdl(board)
    except chess.syzygy.MissingTableError: return None

def dtz(board):
    try: return TB.probe_dtz(board)
    except chess.syzygy.MissingTableError: return None

# ------------------------------------------------------------ positions
curve, signal = [], []
for w, b in CLASSES:
    for _ in range(PER_CLASS):
        board = random_position(w, b)
        v = wdl(board)
        if v not in (2, 0): continue          # wins and draws only (skip cursed / losses)
        curve.append(dict(fen=board.fen(), cls=w + 'v' + b, win=v == 2))
        if v != 2: continue
        kids = []
        for m in board.legal_moves:
            board.push(m)
            if board.is_checkmate(): kids.append(dict(move=m.uci(), fen=board.fen(), win=True, key=0, mate=True))
            else:
                cw = wdl(board)
                zeroing = board.halfmove_clock == 0
                dz = dtz(board) if cw == -2 and not zeroing else 0
                kids.append(dict(move=m.uci(), fen=board.fen(), win=cw == -2, key=0 if zeroing else abs(dz or 0),
                                 mate=False, stalemate=board.is_stalemate()))
            board.pop()
        winning = [k for k in kids if k['win']]
        if not winning: continue
        best = min(k['key'] for k in winning)
        prog = [k for k in winning if k['key'] == best]
        other = [k for k in winning if k['key'] >= best + 4]
        for k in kids: k['progress'] = k in prog
        prog_quiet = [k for k in prog if not k['mate']]     # a mated board has no meaningful static eval
        signal.append(dict(fen=board.fen(), cls=w + 'v' + b, kids=kids,
                           pair=(random.choice(prog_quiet)['fen'], random.choice(other)['fen'])
                           if other and prog_quiet else None))
print('curve positions', len(curve), 'signal positions', len(signal),
      'with a progress/other pair', sum(s['pair'] is not None for s in signal), flush=True)
S = json.load(open('gap/sets.json'))
pairs = S['pairs']

# ------------------------------------------------------------ evaluators (side to move's POV)
def c1_eval(fens):
    open('gap/tmp_fens.txt', 'w').write('\n'.join(fens) + '\n')
    out = subprocess.run(['./abengine/citrus_ab', 'ceval', 'abengine/c1-sb400.cnue', 'gap/tmp_fens.txt'],
                         capture_output=True, text=True, check=True).stdout.split('\n')
    return [float(l.split()[1]) for l in out if l.strip()]   # the engine's integer cp

class SF:
    def __init__(self):
        self.p = subprocess.Popen(['./stockfish19'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.send('uci'); self.wait('uciok')
    def send(self, s): self.p.stdin.write(s + '\n'); self.p.stdin.flush()
    def wait(self, token):
        while True:
            l = self.p.stdout.readline()
            if l.startswith(token): return l
    def eval(self, fen):
        self.send('position fen ' + fen); self.send('eval')
        l = self.wait('Final evaluation')
        m = re.search(r'([+-]?\d+\.\d+)', l)
        if not m: return None                 # in check
        v = float(m.group(1)) * 100
        return v if chess.Board(fen).turn == chess.WHITE else -v   # SF prints White's side

nets = {}
for name, ck in [('l12wk', 'checkpoints/l12wk_cos_final.pt'), ('mix_best', 'checkpoints/mix_best.pt')]:
    model, _ = search_v2.load(ck)
    nets[name] = (model, search_v2.device_for(model))

def cnn_eval(name, fens, with_policy=False):
    model, dev = nets[name]
    vals, tops = [], []
    for i in range(0, len(fens), 512):
        boards = [chess.Board(f) for f in fens[i:i + 512]]
        logits, values = search_v2.evaluate_batch(model, boards, dev)
        vals += values
        if with_policy:
            for b, row in zip(boards, logits):
                moves, idx = policy_indices(b, list(b.legal_moves))
                tops.append(moves[int(np.argmax(row[idx]))].uci() if moves else None)
    return (vals, tops) if with_policy else vals

sf = SF()
def evaluate_all(fens, which, with_policy=False):
    """{net: [side-to-move score]} (None where undefined), and CNN policy tops."""
    res, tops = {}, {}
    if 'c1' in which: res['c1'] = c1_eval(fens)
    for n in ('l12wk', 'mix_best'):
        if n in which:
            if with_policy: res[n], tops[n] = cnn_eval(n, fens, True)
            else: res[n] = cnn_eval(n, fens)
    if 'sf19' in which: res['sf19'] = [sf.eval(f) for f in fens]
    return res, tops

ALL = ['c1', 'l12wk', 'mix_best', 'sf19']
report = {}

# ------------------------------------------------------------ curve
def auc(pos, neg):
    if not pos or not neg: return None
    s = 0.0
    for p in pos:
        for q in neg: s += 1.0 if p > q else 0.5 if p == q else 0.0
    return s / (len(pos) * len(neg))

fens = [c['fen'] for c in curve]
E, _ = evaluate_all(fens, ALL)
report['curve'] = {}
for net in ALL:
    rows = [(c, v) for c, v in zip(curve, E[net]) if v is not None]
    by = {}
    for c, v in rows: by.setdefault((c['cls'], c['win']), []).append(v)
    inside = [auc(by.get((cl, True), []), by.get((cl, False), [])) for cl in {c['cls'] for c in curve}]
    inside = [a for a in inside if a is not None]
    report['curve'][net] = dict(
        pooled_auc=round(auc([v for c, v in rows if c['win']], [v for c, v in rows if not c['win']]), 3),
        within_class_auc=round(st.mean(inside), 3),
        medians={f'{cl} {"win" if w else "draw"}': round(st.median(v), 3) for (cl, w), v in sorted(by.items()) if len(v) >= 10})
    print('curve', net, report['curve'][net], flush=True)

# ------------------------------------------------------------ signal and greedy
sig = [s for s in signal if s['pair']]
kid_fens = [k['fen'] for s in signal for k in s['kids']]
pair_fens = [f for s in sig for f in s['pair']]
K, _ = evaluate_all(kid_fens, ['c1', 'l12wk', 'mix_best'])
P, _ = evaluate_all(pair_fens, ALL)
parent_fens = [s['fen'] for s in signal]
_, TOPS = evaluate_all(parent_fens, ['l12wk', 'mix_best'], with_policy=True)
report['signal'], report['greedy'] = {}, {}
for net in ALL:
    d = []
    for i in range(len(sig)):
        a, b = P[net][2 * i], P[net][2 * i + 1]
        if a is None or b is None: continue
        d.append(-a - (-b))                    # children are defender to move: negate
    wins = sum(x > 0 for x in d) + 0.5 * sum(x == 0 for x in d)
    sd = st.pstdev(d) or 1e-9
    report['signal'][net] = dict(n=len(d), p_progress_higher=round(wins / len(d), 3),
                                 ties=round(sum(x == 0 for x in d) / len(d), 3), mean_over_sd=round(st.mean(d) / sd, 3))
    print('signal', net, report['signal'][net], flush=True)
j = 0
for net in ['c1', 'l12wk', 'mix_best']:
    keep = prog = 0; j = 0
    for s in signal:
        kids = s['kids']; vals = K[net][j:j + len(kids)]; j += len(kids)
        mates = [k for k in kids if k['mate']]
        if mates: choice = mates[0]
        else:
            scored = [(0.0 if k.get('stalemate') else -v, k) for k, v in zip(kids, vals)]
            choice = max(scored, key=lambda t: t[0])[1]
        keep += choice['win']; prog += choice['progress']
    report['greedy'][net + '_value_1ply'] = dict(keeps_win=round(keep / len(signal), 3), progress=round(prog / len(signal), 3))
for net in ['l12wk', 'mix_best']:
    keep = prog = 0
    for s, top in zip(signal, TOPS[net]):
        k = next(k for k in s['kids'] if k['move'] == top)
        keep += k['win']; prog += k['progress']
    report['greedy'][net + '_policy_top1'] = dict(keeps_win=round(keep / len(signal), 3), progress=round(prog / len(signal), 3))
report['greedy']['random_move'] = dict(
    keeps_win=round(st.mean(sum(k['win'] for k in s['kids']) / len(s['kids']) for s in signal), 3),
    progress=round(st.mean(sum(k['progress'] for k in s['kids']) / len(s['kids']) for s in signal), 3))
for k, v in report['greedy'].items(): print('greedy', k, v, flush=True)

# ------------------------------------------------------------ pairs from l12wk's conversions
def fen_of(p):
    b = chess.Board()
    for m in p['moves']: b.push_uci(m)
    return b.fen()
pf = [fen_of(p['early']) for p in pairs] + [fen_of(p['late']) for p in pairs]
G, _ = evaluate_all(pf, ALL)
report['pairs'] = {}
n = len(pairs)
for net in ALL:
    ok = [(G[net][n + i], G[net][i]) for i in range(n) if G[net][i] is not None and G[net][n + i] is not None]
    report['pairs'][net] = dict(n=len(ok), p_later_higher=round((sum(a > b for a, b in ok) + 0.5 * sum(a == b for a, b in ok)) / len(ok), 3))
    print('pairs', net, report['pairs'][net], flush=True)
json.dump(report, open('gap/out_won.json', 'w'), indent=1)
