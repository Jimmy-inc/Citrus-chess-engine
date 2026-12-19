import chess, chess.syzygy, random
TB = chess.syzygy.open_tablebase('data/syzygy_probe')
b = chess.Board('8/8/8/4k3/8/8/3QK3/8 w - - 0 1')
print('parent wdl', TB.probe_wdl(b), 'dtz', TB.probe_dtz(b))
for m in list(b.legal_moves)[:6]:
    b.push(m)
    print(m, 'halfmove', b.halfmove_clock, 'wdl', TB.probe_wdl(b), 'dtz', TB.probe_dtz(b))
    b.pop()
