"""Phase 2: conversion suite. The attacker plays the good side of lopsided match openings.
  python gap/convert.py ARM FIRST LAST
ARM picks attacker / defender / time; FIRST..LAST index gap/sets.json "starts".
A game ends by the rules, or as not converted once Syzygy (<= 5 pieces) says the win is
gone, or 200 plies after the start position. Writes gap/out_conv_ARM_FIRST.jsonl."""
import chess, chess.engine, chess.syzygy, json, sys, time
sys.path.insert(0, '.')
from uci_match import game_over

C1 = './abengine/citrus_ab --weights abengine/c1-sb400.cnue'
C1P = './abengine_conv/citrus_ab --weights abengine/c1-sb400.cnue'
L12 = './run_engine_v2cpp_new.sh'
L12_OPT = {'Checkpoint': 'checkpoints/l12wk_cos_final.pt', 'Backend': 'torch'}
MIX_OPT = {'Checkpoint': 'checkpoints/mix_best.pt', 'Backend': 'torch'}
ARMS = {   # attacker (cmd, options, seconds), defender (cmd, options, seconds)
    'c1_2s':       ((C1, {'Threads': 8}, 2.0), (L12, L12_OPT, 0.5)),
    'c1patch_05':  ((C1P, {'Threads': 8}, 0.5), (L12, L12_OPT, 0.5)),
    'l12_uniform': ((L12, dict(L12_OPT, Smooth='1.0'), 0.5), (C1, {'Threads': 8}, 0.5)),
    'mix_new':     ((L12, MIX_OPT, 0.5), (C1, {'Threads': 8}, 0.5)),
}
arm, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
(acmd, aopt, at), (dcmd, dopt, dt) = ARMS[arm]
starts = json.load(open('gap/sets.json'))['starts'][first:last + 1]
TB = chess.syzygy.open_tablebase('data/syzygy_probe')
att = chess.engine.SimpleEngine.popen_uci(acmd.split()); att.configure(aopt)
dfd = chess.engine.SimpleEngine.popen_uci(dcmd.split()); dfd.configure(dopt)
out = open(f'gap/out_conv_{arm}_{first}.jsonl', 'w')
for i, s in enumerate(starts):
    b = chess.Board()
    for m in s['moves']: b.push_uci(m)
    good = chess.WHITE if s['c1_good_side'] == 'white' else chess.BLACK
    start_ply = b.ply(); gid = object(); t0 = time.time(); reason = None
    while True:
        over = game_over(b)
        if over:
            res, reason = over
            converted = (res == '1-0') == (good == chess.WHITE) and res != '1/2-1/2'
            break
        if b.ply() - start_ply >= 200: converted, reason = False, 'ply cap'; break
        if chess.popcount(b.occupied) <= 5:
            try:
                w = TB.probe_wdl(b)
                if (w if b.turn == good else -w) <= 0: converted, reason = False, 'TB: win gone'; break
            except (chess.syzygy.MissingTableError, KeyError):
                pass
        eng, t = (att, at) if b.turn == good else (dfd, dt)
        b.push(eng.play(b, chess.engine.Limit(time=t), game=gid).move)
    rec = dict(arm=arm, index=first + i, game=s['game'], converted=converted, reason=reason,
               plies=b.ply() - start_ply, seconds=round(time.time() - t0),
               match_c1=s['c1_result'], match_l12=s['l12_result'])
    out.write(json.dumps(rec) + '\n'); out.flush()
    print(rec, flush=True)
att.quit(); dfd.quit()
