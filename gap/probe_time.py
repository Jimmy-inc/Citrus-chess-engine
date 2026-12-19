"""J3 + J4: does more time fix c1's choices? Run from ~/chessbot on a GPU node, -c 8.

Positions (with game history): 150 from the start of c1's slow slides in level-start
losses, and 80 where both engines agreed c1was clearly winning.
Moves from c1 at 0.5 s and 5 s (8 threads) and l12wk at 0.5 s, then Stockfish 19
(8 threads) scores each distinct move with searchmoves, 0.7 s each, plus 1 s unrestricted.
  slide: centipawn loss against Stockfish's best (capped at 500)
  won:   near-best (within 30 cp of best) and kept-win (still >= +200 after the move)"""
import chess, chess.engine, json, statistics as st, sys, time
S = json.load(open('gap/sets.json'))
C1 = './abengine/citrus_ab --weights abengine/c1-sb400.cnue'
L12 = './run_engine_v2cpp_new.sh'
L12_OPT = {'Checkpoint': 'checkpoints/l12wk_cos_final.pt', 'Backend': 'torch'}

def board_of(p):
    b = chess.Board()
    for m in p['moves']: b.push_uci(m)
    return b

items = [('slide', p) for p in S['slide']] + [('won', p) for p in S['won']]
boards = [board_of(p) for _, p in items]
choices = [dict() for _ in items]
for label, cmd, opts, t in [('c1_0.5', C1, {'Threads': 8}, 0.5), ('c1_5', C1, {'Threads': 8}, 5.0),
                            ('l12_0.5', L12, L12_OPT, 0.5)]:
    eng = chess.engine.SimpleEngine.popen_uci(cmd.split()); eng.configure(opts)
    t0 = time.time()
    for b, c in zip(boards, choices):
        r = eng.play(b, chess.engine.Limit(time=t), info=chess.engine.INFO_ALL, game=object())
        c[label] = r.move.uci(); c[label + '_depth'] = r.info.get('depth'); c[label + '_nodes'] = r.info.get('nodes')
    eng.quit()
    print(label, 'done in', round(time.time() - t0), 's', flush=True)
json.dump(choices, open('gap/out_time_moves.json', 'w'))

sf = chess.engine.SimpleEngine.popen_uci(['./stockfish19']); sf.configure({'Threads': 8, 'Hash': 1024})
rows = []
for (kind, _), b, c in zip(items, boards, choices):
    sf.configure({'Clear Hash': None})
    best = sf.analyse(b, chess.engine.Limit(time=1.0))['score'].pov(b.turn).score(mate_score=10000)
    scores = {}
    for m in {c['c1_0.5'], c['c1_5'], c['l12_0.5']}:
        info = sf.analyse(b, chess.engine.Limit(time=0.7), root_moves=[chess.Move.from_uci(m)])
        scores[m] = info['score'].pov(b.turn).score(mate_score=10000)
    best = max([best] + list(scores.values()))
    row = dict(kind=kind, best=best)
    for k in ('c1_0.5', 'c1_5', 'l12_0.5'):
        s = scores[c[k]]
        row[k + '_loss'] = min(500, best - s); row[k + '_kept'] = s >= 200
    rows.append(row)
sf.quit()
out = {}
for kind in ('slide', 'won'):
    rs = [r for r in rows if r['kind'] == kind]
    out[kind] = {k: dict(mean_cp_loss=round(st.mean(r[k + '_loss'] for r in rs), 1),
                         near_best=round(st.mean(r[k + '_loss'] <= 30 for r in rs), 3),
                         kept_win=round(st.mean(r[k + '_kept'] for r in rs), 3) if kind == 'won' else None,
                         median_depth=st.median(c[k + '_depth'] or 0 for (kd, _), c in zip(items, choices) if kd == kind),
                         median_nodes=st.median(c[k + '_nodes'] or 0 for (kd, _), c in zip(items, choices) if kd == kind))
                 for k in ('c1_0.5', 'c1_5', 'l12_0.5')}
    out[kind]['n'] = len(rs)
    print(kind, json.dumps(out[kind], indent=1), flush=True)
json.dump(dict(summary=out, rows=rows), open('gap/out_time.json', 'w'), indent=1)
