"""
play_app.py - play the bot in its own window: board, evaluation bar, move list.

Usage:
    python play_app.py                      # opens an app window
    python play_app.py --sims 4000          # stronger (and slower) bot
    python play_app.py --ckpt checkpoints/v2_best.pt --port 8770
    python play_app.py --no-open            # just serve; open the URL yourself

A small local web server: this script holds the game (python-chess) and runs
the real search (search_v2, on the Mac's GPU); play_app.html draws the board
and talks to it. Nothing leaves the machine - the server only listens on
127.0.0.1. Ctrl-C in the terminal quits.

The evaluation bar shows the bot's own opinion, converted to pawns from
White's side the usual way: cp = 400 * atanh(v), where v is the search's
value on the net's -1..+1 scale. It comes from the bot's search and moves
every ply: a quick 400-simulation look straight after your move (refined
when the bot's full search finishes), then the value of the move it chose.

Pieces are the cburnett set that ships with python-chess (CC BY-SA 3.0,
Colin M.L. Burnett), recoloured.

Options:
    --sims     simulations a move                            (default 2000)
    --ckpt     checkpoint to play   (default checkpoints/mix_best.pt)
    --port     port to serve on                              (default 8765)
    --no-open  do not open a window
"""

import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import chess
import chess.svg

import search_v2 as engine

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "play_app.html")
SIM_CHOICES = (400, 800, 2000, 4000, 8000, 16000)
ANALYSE_SIMS = 400          # a quick look at a position nobody searched yet


# ---------------------------------------------------------------- pieces

WHITE_FILL, WHITE_LINE = "#f9f9f9", "#575552"
BLACK_FILL, BLACK_LINE, BLACK_DETAIL = "#5a5856", "#3c3a38", "#d4d3d1"
FIGURINE = "#c9c8c6"
COLOUR_ATTR = re.compile(r'(fill|stroke)(="|:)(#[0-9a-fA-F]{3,6})')


def recolour(svg, mapping):
    """Swap cburnett's black and white for this theme's, by attribute."""
    def swap(match):
        attr, sep, colour = match.groups()
        tone = "dark" if colour.lower() in ("#000", "#000000") else "light"
        return f"{attr}{sep}{mapping[attr, tone]}"
    return COLOUR_ATTR.sub(swap, svg)


def piece_svgs():
    """Board pieces (wK, bQ, ...) and move-list figurines (fwN, fbN, ...)."""
    themes = {
        "w": {("fill", "light"): WHITE_FILL, ("stroke", "light"): WHITE_FILL,
              ("fill", "dark"): WHITE_LINE, ("stroke", "dark"): WHITE_LINE},
        "b": {("fill", "dark"): BLACK_FILL, ("stroke", "dark"): BLACK_LINE,
              ("fill", "light"): BLACK_DETAIL,
              ("stroke", "light"): BLACK_DETAIL},
        # White's moves: a solid light figurine, as on chess.com
        "fw": {("fill", "light"): FIGURINE, ("stroke", "light"): FIGURINE,
               ("fill", "dark"): "#262421", ("stroke", "dark"): "#262421"},
        # Black's moves: the same shape in outline
        "fb": {("fill", "light"): "none", ("stroke", "light"): "none",
               ("fill", "dark"): FIGURINE, ("stroke", "dark"): FIGURINE},
    }
    out = {}
    for prefix, mapping in themes.items():
        for letter in "PNBRQK":
            symbol = letter.lower() if prefix == "b" else letter
            body = recolour(chess.svg.PIECES[symbol], mapping)
            out[prefix + letter] = ('<svg xmlns="http://www.w3.org/2000/svg" '
                                    f'viewBox="0 0 45 45">{body}</svg>')
    return out


# ---------------------------------------------------------------- the game


def eval_entry(value, mover):
    """An evaluation for the page: value on the mover's -1..+1 scale."""
    white = value if mover == chess.WHITE else -value
    clipped = max(-0.9999, min(0.9999, white))
    cp = round(400 * math.atanh(clipped))
    return {"v": round(white, 4), "cp": cp}


class Game:
    def __init__(self, model, sims):
        self.model = model
        self.sims = sims
        self.lock = threading.Lock()
        self.reset("white")

    def reset(self, human):
        self.board = chess.Board()
        self.human = chess.WHITE if human == "white" else chess.BLACK
        self.evals = [None]                 # one per ply, from White's side
        self.info = None
        engine.clear_cache()

    def search(self, sims):
        start = time.time()
        root = engine.run_search(self.model, self.board.copy(), sims)
        return root, time.time() - start

    def bot_move(self):
        board = self.board
        if board.outcome(claim_draw=True) or board.turn == self.human:
            return
        mover = board.turn
        root, seconds = self.search(self.sims)
        move, ranked = engine.choose(root)
        run = engine.visit_count(root)

        # The position the human left: the visit-weighted average of the
        # bot's options. Then the value of the move it actually chose.
        total = sum(n.visits for _, n in ranked) or 1
        here = sum(n.visits * -n.value for _, n in ranked) / total
        self.evals[-1] = eval_entry(here, mover)
        self.info = {
            "sims": run, "seconds": round(seconds, 2),
            "nps": round(run / seconds) if seconds else 0,
            "top": [{"san": board.san(m), "visits": int(n.visits),
                     "eval": eval_entry(-n.value, mover)}
                    for m, n in ranked[:3]],
        }
        board.push(move)
        self.evals.append(eval_entry(-ranked[0][1].value, mover))

    def analyse_if_needed(self):
        """Fill in the current position's evaluation when nothing has yet -
        a new game, or after a takeback."""
        if self.evals[-1] is not None or self.board.outcome(claim_draw=True):
            return
        root, _ = self.search(ANALYSE_SIMS)
        _, ranked = engine.choose(root)
        total = sum(n.visits for _, n in ranked) or 1
        here = sum(n.visits * -n.value for _, n in ranked) / total
        self.evals[-1] = eval_entry(here, self.board.turn)

    def human_move(self, uci):
        board = self.board
        if board.turn != self.human or board.outcome(claim_draw=True):
            raise ValueError("not your move")
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            raise ValueError(f"{uci} is not legal here")
        board.push(move)
        # A quick look now, so the bar moves with your move instead of
        # waiting for the bot's reply; its full search refines the number.
        # Cheap twice over: 400 sims, and the bot's search then reuses the
        # network evaluations from the cache.
        self.evals.append(None)
        self.analyse_if_needed()

    def undo(self):
        """Take back to the human's previous turn."""
        board = self.board
        if not board.move_stack:
            return
        board.pop()
        if board.turn != self.human and board.move_stack:
            board.pop()
        del self.evals[len(board.move_stack) + 1:]
        if self.evals[-1] is None:
            self.analyse_if_needed()

    def state(self):
        board = self.board
        replay = chess.Board()
        history = []
        for move in board.move_stack:
            piece = replay.piece_at(move.from_square)
            san = replay.san(move)
            letter = "" if piece.piece_type == chess.PAWN or san.startswith(
                "O") else piece.symbol().upper()
            history.append({
                "uci": move.uci(), "piece": letter,
                "san": san[1:] if letter else san,
                "color": "w" if replay.turn == chess.WHITE else "b",
            })
            replay.push(move)
            history[-1]["fen"] = replay.fen()

        legal, promotions = {}, []
        if board.turn == self.human and not board.outcome(claim_draw=True):
            for move in board.legal_moves:
                frm = chess.square_name(move.from_square)
                to = chess.square_name(move.to_square)
                legal.setdefault(frm, [])
                if to not in legal[frm]:
                    legal[frm].append(to)
                if move.promotion:
                    promotions.append(frm + to)

        outcome = board.outcome(claim_draw=True)
        checked = board.king(board.turn) if board.is_check() else None
        return {
            "start_fen": chess.STARTING_FEN, "fen": board.fen(),
            "history": history, "evals": self.evals,
            "turn": "w" if board.turn == chess.WHITE else "b",
            "human": "white" if self.human == chess.WHITE else "black",
            "legal": legal, "promotions": sorted(set(promotions)),
            "check": chess.square_name(checked) if checked is not None else None,
            "result": outcome.result() if outcome else None,
            "reason": outcome.termination.name.replace("_", " ").lower()
            if outcome else None,
            "sims": self.sims, "sim_choices": SIM_CHOICES, "info": self.info,
        }


# ---------------------------------------------------------------- server


def make_handler(game, pieces):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):          # keep the terminal quiet
            pass

        def send(self, code, body, kind):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, payload, code=200):
            self.send(code, json.dumps(payload), "application/json")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                with open(PAGE, "rb") as handle:
                    self.send(200, handle.read(), "text/html; charset=utf-8")
            elif self.path.startswith("/piece/") and self.path.endswith(".svg"):
                svg = pieces.get(self.path[7:-4])
                if svg is None:
                    self.send(404, "no such piece", "text/plain")
                else:
                    self.send(200, svg, "image/svg+xml")
            elif self.path == "/api/state":
                with game.lock:
                    game.analyse_if_needed()
                    self.send_json(game.state())
            else:
                self.send(404, "not found", "text/plain")

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                body = {}
            try:
                with game.lock:
                    if self.path == "/api/new":
                        if int(body.get("sims", game.sims)) in SIM_CHOICES:
                            game.sims = int(body["sims"])
                        game.reset(body.get("human", "white"))
                        if game.board.turn == game.human:
                            game.analyse_if_needed()
                    elif self.path == "/api/move":
                        game.human_move(str(body.get("uci", "")))
                    elif self.path == "/api/bot":
                        game.bot_move()
                    elif self.path == "/api/undo":
                        game.undo()
                    elif self.path == "/api/quit":
                        # Reply first, then stop the server from another
                        # thread - shutdown() waits for this request to end.
                        self.send_json({"bye": True})
                        threading.Thread(target=self.server.shutdown,
                                         daemon=True).start()
                        return
                    elif self.path == "/api/settings":
                        if int(body.get("sims", 0)) in SIM_CHOICES:
                            game.sims = int(body["sims"])
                    else:
                        self.send(404, "not found", "text/plain")
                        return
                    self.send_json(game.state())
            except ValueError as error:
                self.send_json({"error": str(error)}, 400)

    return Handler


def open_window(url):
    """A standalone window via Chrome's app mode if it is installed, so it
    looks like an app rather than a browser tab; otherwise the default
    browser."""
    chrome = "/Applications/Google Chrome.app"
    if sys.platform == "darwin" and os.path.exists(chrome):
        subprocess.Popen(["open", "-na", chrome, "--args", f"--app={url}",
                          "--window-size=1280,860"])
    else:
        webbrowser.open(url)


def citrus_at(port):
    """True if a copy of this app is already serving on `port`."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state",
                                    timeout=5) as reply:
            return "start_fen" in json.load(reply)
    except (OSError, ValueError):
        return False


def bind(port, tries=10):
    """A server socket on `port`, or the next free port above it. Bound
    before the network loads, so a clash costs nothing."""
    for candidate in range(port, port + tries):
        try:
            return ThreadingHTTPServer(("127.0.0.1", candidate),
                                       BaseHTTPRequestHandler), candidate
        except OSError:
            continue
    sys.exit(f"ports {port}-{port + tries - 1} are all in use")


def main():
    ckpt_path = engine.arg("--ckpt", engine.DEFAULT_CKPT)
    sims = engine.arg("--sims", 2000, int)
    port = engine.arg("--port", 8765, int)
    if not os.path.exists(ckpt_path):
        sys.exit(f"no checkpoint at {ckpt_path}")
    if not os.path.exists(PAGE):
        sys.exit(f"missing {PAGE}")

    # Started twice: show the copy that is already running rather than
    # failing with "Address already in use".
    if citrus_at(port):
        url = f"http://127.0.0.1:{port}/"
        print(f"Citrus is already running at {url} - opening a window onto it")
        if "--no-open" not in sys.argv:
            open_window(url)
        return

    server, port = bind(port)
    print(f"loading {ckpt_path} ...", flush=True)
    model, ckpt = engine.load(ckpt_path)
    device = engine.device_for(model)
    game = Game(model, sims)
    with game.lock:
        game.analyse_if_needed()            # warms up the network too

    server.RequestHandlerClass = make_handler(game, piece_svgs())
    url = f"http://127.0.0.1:{port}/"
    print(f"{ckpt_path} (step {ckpt.get('step', 0):,}) on {device}, "
          f"{sims} sims a move")
    print(f"playing at {url}   -   Ctrl-C to quit", flush=True)
    if "--no-open" not in sys.argv:
        open_window(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
