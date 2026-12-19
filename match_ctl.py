"""
match_ctl.py - run cf_pair_match.sh shards across free GPUs while yielding to
other users (modeled on cpuct_ctl.py).

    sbatch -p general -c 1 --mem=1G --time=3-00:00:00 -J match_ctl -o logs/match_ctl.out \\
      --wrap "cd ~/chessbot && ./.venv/bin/python -u match_ctl.py A.ts B.ts TAG --shards 16 --cpuct-a 2.0 --cpuct-b 2.0"
"""
import argparse
import os
import re
import subprocess
import sys
import time

ME = os.environ.get("USER", "UTORID")
HOME = os.path.expanduser("~/chessbot")
POLL, RESERVE = 30, 2
EXCLUDE = ("coral08",)
COMMENT = "Happy to free resources, email EMAIL"
NOT_WAITING = {"Dependency", "DependencyNeverSatisfied", "JobHeldUser", "JobHeldAdmin", "BeginTime",
               "ReqNodeNotAvail", "PartitionDown", "PartitionInactive"}


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def jobs():
    out = []
    for line in sh('squeue -h -o "%i|%u|%j|%T|%r|%V"').splitlines():
        p = line.split("|")
        if len(p) == 6:
            out.append(dict(id=p[0], user=p[1], name=p[2], state=p[3], reason=p[4], submit=p[5]))
    return out


def free_gpus():
    used = tot = 0
    for line in sh('sinfo -N -h -p general -O "NodeList:20,Gres:30,GresUsed:40,StateLong:20"').splitlines():
        p = line.split()
        if len(p) < 4 or any(s in p[3] for s in ("down", "drain", "fail", "maint")):
            continue
        if p[0] in EXCLUDE:          # the bot's node: never ours for matches
            continue
        t = re.search(r"gpu(?::\w+)?:(\d+)", p[1])
        u = re.search(r"gpu(?::\w+)?:(\d+)", p[2])
        tot += int(t.group(1)) if t else 0
        used += int(u.group(1)) if u else 0
    return tot - used


def submit(args, seed):
    env = (f"LAUNCHER={args.launcher} CPUCT_A={args.cpuct_a} CPUCT_B={args.cpuct_b} "
           f"BACKEND_A={args.backend_a} BACKEND_B={args.backend_b} OPT_A={args.opt_a} OPT_B={args.opt_b}")
    cpus, mem = (4, 16) if args.gpus == 1 else (6, 24)
    return sh(
        f'cd {HOME} && {env} sbatch --parsable -p general --gres gpu:{args.gpus} -c {cpus} '
        f'--mem={mem}G --time=6:00:00 --exclude={",".join(EXCLUDE)} -J {args.tag} --comment "{COMMENT}" -o logs/{args.tag}_s{seed}.out '
        f'cf_pair_match.sh {args.a} {args.b} {args.tag} {seed} {args.games}'
    ).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("tag")
    ap.add_argument("--shards", type=int, default=16)
    ap.add_argument("--seed0", type=int, default=1)
    ap.add_argument("--games", type=int, default=126)
    ap.add_argument("--cpuct-a", default="2.0")
    ap.add_argument("--cpuct-b", default="2.0")
    # Dec 9: each side's Backend, the launcher, and GPUs a shard (2 for cuda2)
    ap.add_argument("--backend-a", default="torch")
    ap.add_argument("--backend-b", default="torch")
    ap.add_argument("--launcher", default="./run_engine_bot_graph2.sh")
    ap.add_argument("--gpus", type=int, default=1)
    # Dec 10: more UCI options for one side, comma separated (e.g. Quiesce=1)
    ap.add_argument("--opt-a", default="")
    ap.add_argument("--opt-b", default="")
    args = ap.parse_args()

    log(f"{args.a} vs {args.b}, tag {args.tag}, {args.shards} shards x {args.games} games, "
        f"cpuct {args.cpuct_a} vs {args.cpuct_b}, backend {args.backend_a} vs {args.backend_b}, "
        f"{args.gpus} GPU(s) a shard, {args.launcher}, opts A [{args.opt_a}] B [{args.opt_b}], seeds from {args.seed0}")
    started = 0
    seed = args.seed0
    while True:
        js = jobs()
        mine = [j for j in js if j["user"] == ME and j["name"] == args.tag]
        waiting = [j for j in js if j["user"] != ME and j["state"] == "PENDING" and j["reason"] not in NOT_WAITING]
        ours_waiting = [j for j in js if j["user"] == ME and j["name"] != args.tag
                        and j["state"] == "PENDING" and j["reason"] not in NOT_WAITING]
        if os.path.exists(os.path.join(HOME, "match_STOP")):
            if mine:
                sh("scancel " + " ".join(j["id"] for j in mine))
            log(f"STOP: cancelled {len(mine)} shard(s); exiting")
            return
        if waiting:
            for j in mine:
                if j["state"] == "PENDING":
                    sh(f"scancel {j['id']}")
                    started -= 1
                    log(f"withdrew pending shard {j['id']}")
            run = sorted([j for j in mine if j["state"] == "RUNNING"], key=lambda j: j["submit"])
            if run:
                sh(f"scancel {run[-1]['id']}")
                started -= 1
                log(f"yield: cancelled shard {run[-1]['id']} for {', '.join(sorted({j['user'] for j in waiting}))}")
            time.sleep(POLL)
            continue
        others_active = any(j["user"] != ME for j in js)
        free = free_gpus() - (RESERVE if others_active else 0)
        pending = [j for j in mine if j["state"] == "PENDING"]
        if started < args.shards and free >= args.gpus and not pending and not ours_waiting:
            to_launch = min(free // args.gpus, args.shards - started)
            for _ in range(to_launch):
                jid = submit(args, seed)
                log(f"shard seed {seed}: submitted {jid} ({free} GPU(s) free)")
                free -= args.gpus
                seed += 1
                started += 1
        elif started >= args.shards and not mine:
            log("all shards done; exiting")
            return
        time.sleep(POLL)


if __name__ == "__main__":
    main()
