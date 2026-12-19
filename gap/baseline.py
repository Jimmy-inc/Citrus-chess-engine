"""Match baselines for the 30 conversion starts, under convert.py's rule: a win counts only
if it came within 200 plies of the start position (ply 8)."""
import chess.pgn, glob, json, sys
S = json.load(open('sets.json'))['starts']
want = {tuple(s['game']): s for s in S}
res = {}
for f in sorted(glob.glob(sys.argv[1] + '/*.pgn')):
    seed = f.split('_s')[-1].split('.')[0]
    fh = open(f)
    while (g := chess.pgn.read_game(fh)):
        rnd, half = g.headers['Round'].split('.')
        s = want.get((seed, rnd))
        if not s: continue
        plies = sum(1 for _ in g.mainline())
        white_won = g.headers['Result'] == '1-0'; black_won = g.headers['Result'] == '0-1'
        good_white = s['c1_good_side'] == 'white'
        conv = (white_won if good_white else black_won) and plies - 8 <= 200
        attacker = g.headers['White'] if good_white else g.headers['Black']
        res[(seed, rnd, attacker)] = conv
c1 = [res.get((s['game'][0], s['game'][1], 'c1sb400')) for s in S]
l12 = [res.get((s['game'][0], s['game'][1], 'l12wk_cos')) for s in S]
print('first 15: c1', sum(c1[:15]), 'l12', sum(l12[:15]), '| last 15: c1', sum(c1[15:]), 'l12', sum(l12[15:]))
print('all 30: c1', sum(c1), '/ 30, l12wk', sum(l12), '/ 30')
json.dump(dict(c1=c1, l12=l12), open('baseline.json', 'w'))
