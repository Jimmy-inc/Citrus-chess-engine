"""
netprobe.py - raw TCP between two cluster nodes: can they connect, and how
fast is the link? Run the server on one node and the client on the other.

    python netprobe.py server PORT
    python netprobe.py client HOST PORT

Three connections, in order:
  1. client -> server bulk send for SECONDS (rate measured by the receiver)
  2. server -> client bulk send for SECONDS
  3. 2,000 round trips of 64 bytes (latency; TCP_NODELAY)
"""
import socket
import statistics
import sys
import time

SECONDS = 15
CHUNK = 4 << 20


def send_for(sock, seconds):
    buf = b"\0" * CHUNK
    n, t0 = 0, time.time()
    while time.time() - t0 < seconds:
        sock.sendall(buf)
        n += CHUNK
    sock.shutdown(socket.SHUT_WR)
    return n, time.time() - t0


def recv_all(sock):
    n, t0 = 0, None
    while True:
        b = sock.recv(CHUNK)
        if not b:
            break
        if t0 is None:
            t0 = time.time()
        n += len(b)
    return n, time.time() - (t0 or time.time())


def gbit(n, dt):
    return n * 8 / max(dt, 1e-9) / 1e9


def server(port):
    ls = socket.socket()
    ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ls.bind(("0.0.0.0", port))
    ls.listen(1)
    print(f"server listening on {socket.gethostname()}:{port}", flush=True)
    c, addr = ls.accept()
    n, dt = recv_all(c)
    c.close()
    print(f"[1] client->server: {n / 1e9:.2f} GB in {dt:.1f} s = {gbit(n, dt):.2f} Gbit/s (from {addr[0]})", flush=True)
    c, _ = ls.accept()
    n, dt = send_for(c, SECONDS)
    c.close()
    print(f"[2] server->client: sent {n / 1e9:.2f} GB in {dt:.1f} s (receiver reports the rate)", flush=True)
    c, _ = ls.accept()
    c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    while True:
        b = c.recv(64)
        if not b:
            break
        c.sendall(b)
    c.close()
    print("[3] echo done", flush=True)


def connect(host, port, deadline=120):
    t0 = time.time()
    while True:
        try:
            return socket.create_connection((host, port), timeout=10)
        except OSError as e:
            if time.time() - t0 > deadline:
                print(f"CANNOT CONNECT to {host}:{port} after {deadline} s: {e}", flush=True)
                sys.exit(2)
            time.sleep(2)


def client(host, port):
    s = connect(host, port)
    print(f"connected to {host}:{port}", flush=True)
    n, dt = send_for(s, SECONDS)
    s.close()
    print(f"[1] client->server: sent {n / 1e9:.2f} GB in {dt:.1f} s (sender view {gbit(n, dt):.2f} Gbit/s)", flush=True)
    s = connect(host, port)
    n, dt = recv_all(s)
    s.close()
    print(f"[2] server->client: {n / 1e9:.2f} GB in {dt:.1f} s = {gbit(n, dt):.2f} Gbit/s", flush=True)
    s = connect(host, port)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    msg, rtts = b"x" * 64, []
    for _ in range(2000):
        t = time.perf_counter()
        s.sendall(msg)
        got = 0
        while got < 64:
            got += len(s.recv(64 - got))
        rtts.append((time.perf_counter() - t) * 1e6)
    s.close()
    rtts.sort()
    print(f"[3] round trip: median {statistics.median(rtts):.0f} us, p99 {rtts[int(0.99 * len(rtts))]:.0f} us", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "server":
        server(int(sys.argv[2]))
    else:
        client(sys.argv[2], int(sys.argv[3]))
