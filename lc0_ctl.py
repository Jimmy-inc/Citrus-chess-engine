"""
lc0_ctl.py - runs the Citrus vs Leela Chess Zero match (lc0_match.sh) as shards on
the cluster's free GPUs while leaving room for everyone else (Jimmy, Dec 4). The
same rules as cpuct_ctl.py. Every POLL seconds it:
  1. cancels one shard of ours (the newest) while another user's job waits for
     resources; a cancelled shard's finished games still count (match_status.sh
     reads each log's last progress line); the shard is started again later under
     the next fresh seed;
  2. otherwise submits the next shard when a GPU is free, keeping RESERVE GPUs free
     while anyone else has jobs on the cluster (all of them when it is ours alone),
     and submits nothing while another job of ours waits for a GPU;
  3. stops submitting once SHARDS shards have been started, exits when they are all
     done, or at once (cancelling its shards) when ~/chessbot/lc0_STOP exists.
Shards are 126 games (63 colour-swapped openings), seeds SEED0, SEED0 + 1, ...;
logs logs/TAG_sSEED.out, PGNs data/TAG_sSEED.pgn. Never coral08 (the bot's node).
    sbatch -p general -c 1 --mem=1G --time=3-00:00:00 -J lc0_ctl -o logs/lc0_ctl.out \\
      --wrap "cd ~/chessbot && ./.venv/bin/python -u lc0_ctl.py citrus_vs_lc0 1 8"
    ssh teach chessbot/match_status.sh citrus_vs_lc0
"""
import os
import re
import subprocess
import sys
import time

TAG, SEED0, SHARDS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
GAMES = 126
ME = os.environ.get("USER", "UTORID")
HOME = os.path.expanduser("~/chessbot")
POLL, RESERVE = 30, 2
COMMENT = "Happy to free resources, email EMAIL"
EXCLUDE = "coral08"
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
    """Free GPUs on usable nodes other than EXCLUDE."""
    used = tot = 0
    for line in sh('sinfo -N -h -p general -O "NodeList:20,Gres:30,GresUsed:40,StateLong:20"').splitlines():
        p = line.split()
        if len(p) < 4 or p[0] == EXCLUDE or any(s in p[3] for s in ("down", "drain", "fail", "maint")):
            continue
        t = re.search(r"gpu(?::\w+)?:(\d+)", p[1]); u = re.search(r"gpu(?::\w+)?:(\d+)", p[2])
        tot += int(t.group(1)) if t else 0
        used += int(u.group(1)) if u else 0
    return tot - used


def submit(seed):
    return sh(f'cd {HOME} && sbatch --parsable -p general --gres gpu:1 -c 4 --mem=16G --time=6:00:00 '
              f'--exclude={EXCLUDE} -J {TAG} --comment "{COMMENT}" -o logs/{TAG}_s{seed}.out '
              f'lc0_match.sh {TAG} {seed} {GAMES}').strip()


def main():
    log(f"Citrus vs Lc0: {SHARDS} shards x {GAMES} games, tag {TAG}, seeds from {SEED0}")
    started, seed = 0, SEED0
    while True:
        js = jobs()
        mine = [j for j in js if j["user"] == ME and j["name"] == TAG]
        waiting = [j for j in js if j["user"] != ME and j["state"] == "PENDING" and j["reason"] not in NOT_WAITING]
        ours_waiting = [j for j in js if j["user"] == ME and j["name"] != TAG
                        and j["state"] == "PENDING" and j["reason"] not in NOT_WAITING]
        if os.path.exists(os.path.join(HOME, "lc0_STOP")):
            if mine:
                sh("scancel " + " ".join(j["id"] for j in mine))
            log(f"STOP: cancelled {len(mine)} shard(s); exiting")
            return
        if waiting:
            for j in mine:
                if j["state"] == "PENDING":
                    sh(f"scancel {j['id']}"); started -= 1
                    log(f"withdrew pending shard {j['id']}")
            run = sorted([j for j in mine if j["state"] == "RUNNING"], key=lambda j: j["submit"])
            if run:
                sh(f"scancel {run[-1]['id']}"); started -= 1
                log(f"yield: cancelled shard {run[-1]['id']} for {', '.join(sorted({j['user'] for j in waiting}))}")
            time.sleep(POLL)
            continue
        others_active = any(j["user"] != ME for j in js)
        free = free_gpus() - (RESERVE if others_active else 0)
        pending = [j for j in mine if j["state"] == "PENDING"]
        if started < SHARDS and free > 0 and not pending and not ours_waiting:
            jid = submit(seed)
            log(f"shard seed {seed}: submitted {jid} ({free} GPU(s) free beyond the reserve)")
            seed += 1; started += 1
        elif started >= SHARDS and not mine:
            log("all shards done; exiting")
            return
        time.sleep(POLL)


if __name__ == "__main__":
    main()
