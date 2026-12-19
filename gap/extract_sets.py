"""Position sets for the c1-vs-l12wk gap tests, from the Nov 19 match PGNs.

won       first point where both engines agree c1 is clearly winning (c1 to move), any outcome
slide     c1 to move, within 8 plies before its own eval first crosses -150, in losses from a level start
pairs     two positions (attacker to move, 10 plies apart) in l12wk's successful conversions
starts    lopsided openings (|l12wk first eval| >= 150) with each engine's match result on the good side
Each position keeps its move list from the start, so engines see the game history."""
import chess.pgn, glob, json, random, sys
C = 'c1sb400'
pgns = sys.argv[1:]
random.seed(1)
won, slide, pairs, starts = [], [], [], {}
for f in sorted(pgns):
    seed = f.split('_s')[-1].split('.')[0]
    fh = open(f)
    while (g := chess.pgn.read_game(fh)):
        h = g.headers; cw = h['White'] == C
        sc = {'1-0': 1, '0-1': 0}.get(h['Result'], .5); c1s = sc if cw else 1 - sc
        b = g.board(); moves = []; evs = []   # (index into moves after push, c1-POV cp, who moved)
        for n in g.mainline():
            c1_moving = (b.turn == chess.WHITE) == cw
            b.push(n.move); moves.append(n.move.uci())
            e = n.eval()
            if e is None: continue
            cp = e.white().score(mate_score=10000); cp = cp if cw else -cp
            evs.append((len(moves), cp, 'c1' if c1_moving else 'lc'))
        def pos(k):  # position after the first k moves
            bb = chess.Board()
            for m in moves[:k]: bb.push_uci(m)
            return dict(moves=moves[:k], fen=bb.fen())
        key = (seed, h['Round'].split('.')[0])
        # won: 4 evals in a row with both agreeing
        run = 0; w_at = None
        for i, (k, cp, who) in enumerate(evs):
            run = run + 1 if cp >= (150 if who == 'c1' else 300) else 0
            if run >= 4: w_at = evs[i - 3][0]; break
        if w_at is not None:
            k = w_at if pos(w_at) and ((w_at % 2 == 0) == cw) else w_at + 1   # c1 to move
            if k < len(moves): won.append(dict(pos(k), game=key, c1_result=c1s))
        # slide
        c1e = [(k, cp) for k, cp, who in evs if who == 'c1']
        lce = [(k, cp) for k, cp, who in evs if who == 'lc']
        if c1s == 0 and c1e and c1e[0][1] >= -100 and not (lce and lce[0][1] < -300):
            cross = next((k for k, cp in c1e if cp <= -150), None)
            if cross:
                cands = [k - 1 for k, cp in c1e if cross - 8 <= k <= cross]   # positions c1 moved from
                for k in random.sample(cands, min(2, len(cands))):
                    slide.append(dict(pos(k), game=key))
        # pairs along l12wk's successful conversions
        if c1s == 0:
            run = 0; at = None
            for i, (k, cp, who) in enumerate(evs):
                run = run + 1 if cp <= -(150 if who == 'c1' else 300) else 0
                if run >= 4: at = evs[i - 3][0]; break
            if at is not None:
                lc_turn = [k for k in range(at, len(moves) - 12) if (k % 2 == 0) != cw]
                for k in random.sample(lc_turn, min(3, len(lc_turn))):
                    pairs.append(dict(early=pos(k), late=pos(k + 10), game=key))
        # starts: opening position after ply 8, l12wk's first eval gives the good side
        lc_first = next((cp for k, cp, who in evs if who == 'lc'), None)
        if lc_first is not None:
            white_good_c1pov = lc_first  # c1 POV
            c1_good = lc_first >= 150; l12_good = lc_first <= -150
            d = starts.setdefault(key, dict(pos(8), balance=[]))
            d['balance'].append(abs(lc_first))
            if c1_good: d['c1_good_side'] = 'white' if cw else 'black'; d['c1_result'] = c1s
            if l12_good: d['l12_good_side'] = 'black' if cw else 'white'; d['l12_result'] = 1 - c1s
st = [dict(v, game=k) for k, v in starts.items() if 'c1_result' in v and 'l12_result' in v and v['c1_good_side'] == v['l12_good_side']]
random.shuffle(won); random.shuffle(slide); random.shuffle(pairs); random.shuffle(st)
out = dict(won=won[:80], slide=slide[:150], pairs=pairs[:300], starts=st[:30])
for k, v in out.items(): print(k, len(v), 'of', len({'won': won, 'slide': slide, 'pairs': pairs, 'starts': st}[k]))
s = out['starts']
print('starts: c1 converted', sum(x['c1_result'] == 1 for x in s), '/', len(s), '; l12wk converted', sum(x['l12_result'] == 1 for x in s))
print('won: c1 went on to win', sum(x['c1_result'] == 1 for x in out['won']), '/', len(out['won']))
json.dump(out, open('sets.json', 'w'))
