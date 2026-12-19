"""
unc_ctl.py - cpuct_ctl.py for Jimmy's uncertainty-scaled cpuct (Dec 8): shards of
unc_match.sh POWER SEED 126 TAG on free GPUs, with cpuct_ctl's manners (yield one
shard per poll while anyone else waits, keep RESERVE GPUs free while others are
active, nothing while another job of ours waits), never on coral08 (the bot).
POWER may list several values with shard counts, "0.5:8,1.0:8"; all start at SEED0.
Stop: touch ~/chessbot/unc_STOP.
    sbatch -p general -c 1 --mem=1G --time=3-00:00:00 -J unc_ctl -o logs/unc_ctl.out \\
      --wrap "cd ~/chessbot && ./.venv/bin/python -u unc_ctl.py 0.5:8,1.0:8 unc 1"
"""
import os
import re
import subprocess
import sys
import time

SPEC, TAG, SEED0 = sys.argv[1], sys.argv[2], int(sys.argv[3])
SHARDS = int(sys.argv[4]) if len(sys.argv) > 4 and not sys.argv[4].startswith("--") else 0
TARGET = {}
for part in SPEC.split(","):
    c, _, n = part.partition(":")
    TARGET[c] = int(n) if n else SHARDS
ME = os.environ.get("USER", "UTORID")
HOME = os.path.expanduser("~/chessbot")
POLL, RESERVE = 30, 2
COMMENT = "Happy to free resources, email EMAIL"
NAMES = {f"{TAG}_{c}": c for c in TARGET}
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


EXCLUDE = ("coral08",)


def free_gpus():
    used = tot = 0
    for line in sh('sinfo -N -h -p general -O "NodeList:20,Gres:30,GresUsed:40,StateLong:20"').splitlines():
        p = line.split()
        if len(p) < 4 or p[0] in EXCLUDE or any(s in p[3] for s in ("down", "drain", "fail", "maint")):
            continue
        t = re.search(r"gpu(?::\w+)?:(\d+)", p[1]); u = re.search(r"gpu(?::\w+)?:(\d+)", p[2])
        tot += int(t.group(1)) if t else 0
        used += int(u.group(1)) if u else 0
    return tot - used


def submit(c, seed):
    return sh(f'cd {HOME} && sbatch --parsable -p general --gres gpu:1 -c 4 --exclude={",".join(EXCLUDE)} '
              f'--mem=16G --time=6:00:00 -J {TAG}_{c} --comment "{COMMENT}" -o logs/{TAG}_{c}_s{seed}.out '
              f'unc_match.sh {c} {seed} 126 {TAG}').strip()


def main():
    log("UncPower " + ", ".join(f"{c} ({n} shards)" for c, n in TARGET.items())
        + f" vs 0, tag {TAG}, seeds from {SEED0}")
    started = {c: 0 for c in TARGET}
    seed = {c: SEED0 for c in TARGET}
    while True:
        js = jobs()
        mine = [j for j in js if j["user"] == ME and j["name"] in NAMES]
        waiting = [j for j in js if j["user"] != ME and j["state"] == "PENDING" and j["reason"] not in NOT_WAITING]
        ours_waiting = [j for j in js if j["user"] == ME and j["name"] not in NAMES
                        and j["state"] == "PENDING" and j["reason"] not in NOT_WAITING]
        if os.path.exists(os.path.join(HOME, "unc_STOP")):
            if mine:
                sh("scancel " + " ".join(j["id"] for j in mine))
            log(f"STOP: cancelled {len(mine)} shard(s); exiting")
            return
        if waiting:
            for j in mine:
                if j["state"] == "PENDING":
                    sh(f"scancel {j['id']}"); started[NAMES[j["name"]]] -= 1
                    log(f"withdrew pending shard {j['id']}")
            run = sorted([j for j in mine if j["state"] == "RUNNING"], key=lambda j: j["submit"])
            if run:
                sh(f"scancel {run[-1]['id']}"); started[NAMES[run[-1]["name"]]] -= 1
                log(f"yield: cancelled shard {run[-1]['id']} for {', '.join(sorted({j['user'] for j in waiting}))}")
            time.sleep(POLL)
            continue
        others_active = any(j["user"] != ME for j in js)
        free = free_gpus() - (RESERVE if others_active else 0)
        pending = [j for j in mine if j["state"] == "PENDING"]
        todo = [c for c in TARGET if started[c] < TARGET[c]]
        if todo and free > 0 and not pending and not ours_waiting:
            c = min(todo, key=lambda c: started[c] / TARGET[c])
            jid = submit(c, seed[c])
            log(f"UncPower {c} shard seed {seed[c]}: submitted {jid} ({free} GPU(s) free beyond the reserve)")
            seed[c] += 1; started[c] += 1
        elif not todo and not mine:
            log("all shards done; exiting")
            return
        time.sleep(POLL)


if __name__ == "__main__":
    main()
