import time, random, chess, chess.syzygy
TB = chess.syzygy.open_tablebase('data/syzygy_probe')
random.seed(1)
def random_position(w, b):
    tries = 0
    while True:
        tries += 1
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
        if board.is_valid() and not board.is_game_over(): return board, tries
        if tries > 2000: return None, tries
for w, b in [('KQ','K'),('KP','K'),('KB','K'),('KQ','KR'),('KRP','KR')]:
    t = time.time(); bd, tries = random_position(w, b)
    print(w+'v'+b, 'tries', tries, 'valid' if bd else 'NEVER VALID', round(time.time()-t, 3), flush=True)
    if bd:
        t = time.time()
        try: print('  wdl', TB.probe_wdl(bd), round(time.time()-t, 3))
        except Exception as e: print('  probe error', type(e).__name__, e)
