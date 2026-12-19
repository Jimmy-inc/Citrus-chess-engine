"""J1: speed and time use. Run from ~/chessbot on a coral node with -c 8 and a GPU.

1. c1 and Stockfish 19 at movetime 0.5 s on 30 slide positions, 1 and 8 threads:
   nodes/s, depth, wall time used.
2. 10 match games (5 colour-swapped starts) c1 vs l12wk at 0.5 s, as in the match,
   logging c1's nodes/s and depth and each engine's wall time per move.
3. c1 alone on 40 positions from those games: standalone nodes/s on the same
   positions, so (2) / (3) is the slowdown from sharing the node with l12wk."""
import chess, chess.engine, json, random, statistics as st, sys, time
sys.path.insert(0, '.')
from uci_match import game_over

S = json.load(open('gap/sets.json'))
C1 = './abengine/citrus_ab --weights abengine/c1-sb400.cnue'
L12 = './run_engine_v2cpp_new.sh'
L12_OPT = {'Checkpoint': 'checkpoints/l12wk_cos_final.pt', 'Backend': 'torch'}
SF = './stockfish19'
out = {}

def board_of(p):
    b = chess.Board()
    for m in p['moves']: b.push_uci(m)
    return b

def timed(eng, b, t):
    t0 = time.time()
    r = eng.play(b, chess.engine.Limit(time=t), info=chess.engine.INFO_ALL, game=object())
    return r, time.time() - t0

def summary(rows):
    return {k: round(st.median(r[k] for r in rows), 3) for k in rows[0]}

# 1
pos = [board_of(p) for p in S['slide'][:30]]
for name, cmd, opts in [('c1', C1, {}), ('sf19', SF, {'Hash': 256})]:
    for th in (1, 8):
        eng = chess.engine.SimpleEngine.popen_uci(cmd.split())
        eng.configure(dict(opts, Threads=th))
        rows = []
        for b in pos:
            r, wall = timed(eng, b, 0.5)
            rows.append(dict(nps=r.info.get('nps', 0), depth=r.info.get('depth', 0), nodes=r.info.get('nodes', 0), wall=wall))
        eng.quit()
        out[f'{name}_t{th}'] = summary(rows)
        print(name, th, 'threads', out[f'{name}_t{th}'], flush=True)

# 2
c1 = chess.engine.SimpleEngine.popen_uci(C1.split()); c1.configure({'Threads': 8})
l12 = chess.engine.SimpleEngine.popen_uci(L12.split()); l12.configure(L12_OPT)
c1_rows, l12_rows, positions = [], [], []
for s in S['starts'][:5]:
    for c1_white in (True, False):
        b = board_of(s); gid = object()
        while game_over(b) is None and b.ply() < 158:
            c1_turn = (b.turn == chess.WHITE) == c1_white
            eng = c1 if c1_turn else l12
            t0 = time.time()
            r = eng.play(b, chess.engine.Limit(time=0.5), info=chess.engine.INFO_ALL, game=gid)
            wall = time.time() - t0
            row = dict(nps=r.info.get('nps', 0), depth=r.info.get('depth', 0), nodes=r.info.get('nodes', 0), wall=wall)
            if c1_turn:
                c1_rows.append(row); positions.append(b.copy())
            else:
                l12_rows.append(row)
            b.push(r.move)
        print('game done, ply', b.ply(), flush=True)
c1.quit(); l12.quit()
out['c1_in_match'] = summary(c1_rows); out['l12_in_match'] = summary(l12_rows)
print('c1 in match', out['c1_in_match']); print('l12wk in match', out['l12_in_match'], flush=True)

# 3
random.seed(1)
sample = random.sample(range(len(positions)), min(40, len(positions)))
c1 = chess.engine.SimpleEngine.popen_uci(C1.split()); c1.configure({'Threads': 8})
alone, paired = [], []
for i in sample:
    r, wall = timed(c1, positions[i], 0.5)
    alone.append(dict(nps=r.info.get('nps', 0), depth=r.info.get('depth', 0), nodes=r.info.get('nodes', 0), wall=wall))
    paired.append(c1_rows[i])
c1.quit()
out['c1_alone_same_positions'] = summary(alone); out['c1_in_match_same_positions'] = summary(paired)
ratio = st.median(p['nps'] / max(a['nps'], 1) for p, a in zip(paired, alone))
out['in_match_over_alone_nps'] = round(ratio, 3)
print('same positions: alone', out['c1_alone_same_positions'], 'in match', out['c1_in_match_same_positions'], 'ratio', ratio)
json.dump(out, open('gap/out_speed.json', 'w'), indent=1)
