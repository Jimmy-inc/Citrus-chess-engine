"""
(Nov 30: a copy of loop/controller.py for the self-play loop, sp/: actors run
`v2cpp_sp plabel`, the srch24 recipe of 800-simulation PUCT labels, on the BT4
stream with the current transformer; names sp_*. Otherwise unchanged.)

sp/controller.py - runs the self-play loop on the cluster's free GPUs while
leaving room for everyone else. Started as a 1-core job by sp/controller.sh;
every POLL seconds it:

  1. Yields first. If any other user's job is pending (waiting for
     resources, not for a dependency or a hold), it cancels one actor per
     poll, from the node where we hold the most GPUs (so a whole node frees
     with the fewest cancellations), until their job starts.
     Our own pending actors are withdrawn too.
  2. Keeps one learner job (sp_learner, 1 GPU) running; resubmits it if it
     ends. The learner is never cancelled for others: it holds the loop's
     state, and one GPU is what any other single job of ours holds.
  3. Fills free GPUs with actors (sp_actor_S, 1 GPU, 2 cores, 8 GB, 6 h), one
     submission per poll and only while none of ours is pending. While any
     other user has a job on the cluster it leaves RESERVE GPUs free (a wholly
     idle node, the highest-numbered, kept out of reach with --exclude; else
     free GPUs may not drop below RESERVE). When the cluster is ours alone it
     uses every GPU, and yields as soon as anyone's job is pending.
  4. Stops cleanly when sp/STOP exists: cancels the actors, lets the
     learner finish its current publish interval only if sp/STOP says
     "keep-learner", otherwise cancels it too, and exits.

Every decision is logged with the cluster state that led to it.
"""
import os
import re
import subprocess
import sys
import time

ME = os.environ.get("USER", "UTORID")
HOME = os.path.expanduser("~/chessbot")
LOOP = os.path.join(HOME, "sp")
POLL = 30
RESERVE = 2              # GPUs left free while anyone else has jobs on the cluster
MAX_ACTORS = 11          # with the learner, all 12 GPUs when the cluster is ours alone
SLOTS = 12               # actors split the source files 12 ways (actor.sh)
COMMENT = "Happy to free resources, email EMAIL"
NOT_WAITING_FOR_US = {"Dependency", "DependencyNeverSatisfied", "JobHeldUser", "JobHeldAdmin",
                      "BeginTime", "PartitionTimeLimit", "QOSMaxJobsPerUserLimit",
                      "AssocMaxJobsLimit", "ReqNodeNotAvail", "PartitionDown", "PartitionInactive"}


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def jobs():
    out = []
    for line in sh('squeue -h -o "%i|%u|%j|%T|%r|%N|%b|%V"').splitlines():
        p = line.split("|")
        if len(p) == 8:
            out.append(dict(id=p[0], user=p[1], name=p[2], state=p[3], reason=p[4],
                            node=p[5], gres=p[6], submit=p[7]))
    return out


def gpus_used():
    """GPUs in use per node. This Slurm does not list GPUs in a node's
    AllocTRES (found Nov 20: the first controller saw all 12 as free), so
    read sinfo's GresUsed (e.g. "gpu:2", or "gpu:a4000:1(IDX:0)")."""
    used = {}
    for line in sh('sinfo -N -h -O "NodeList:30,GresUsed:60"').splitlines():
        p = line.split()
        if len(p) >= 2:
            m = re.search(r"gpu(?::[A-Za-z0-9_]+)?:(\d+)", p[1])
            used[p[0]] = int(m.group(1)) if m else 0
    return used


def nodes():
    out = {}
    used = gpus_used()
    for line in sh("scontrol -o show node").splitlines():
        f = dict(kv.split("=", 1) for kv in line.split() if "=" in kv)
        name = f.get("NodeName")
        if not name or not name.startswith("coral"):
            continue
        state = f.get("State", "")
        gtot = int(re.search(r"gpu:(\d+)", f.get("Gres", "gpu:0")).group(1))
        galloc = used.get(name, gtot)       # unknown: assume busy, never over-commit
        out[name] = dict(
            ok=not any(s in state for s in ("DOWN", "DRAIN", "FAIL", "MAINT", "NOT_RESPONDING")),
            gpu_free=gtot - galloc, gpu_tot=gtot,
            cpu_free=int(f.get("CPUTot", 0)) - int(f.get("CPUAlloc", 0)),
            mem_free=int(f.get("RealMemory", 0)) - int(f.get("AllocMem", 0)),
            idle=galloc == 0 and int(f.get("CPUAlloc", 0)) == 0)
    return out


def submit_learner():
    return sh(f'cd {HOME} && sbatch --parsable -p general --gres=gpu:1 -c 4 --mem=32G --time=3-00:00:00 '
              f'-J sp_learner --comment "{COMMENT}" -o {LOOP}/logs/learner_%j.out sp/learner.sh').strip()


EVAL_EVERY = 3 * 3600    # seconds between strength checks


def newest_snapshot():
    snaps = [f for f in os.listdir(os.path.join(LOOP, "nets")) if re.match(r"sp_step\d+\.pt$", f)]
    if not snaps:
        return None
    return os.path.join(LOOP, "nets", max(snaps, key=lambda f: int(re.search(r"\d+", f).group())))


def submit_eval(snap, exclude):
    ex = f"--exclude={exclude}" if exclude else ""
    return sh(f'cd {HOME} && sbatch --parsable -p general --gres=gpu:1 -c 4 --mem=16G --time=4:00:00 {ex} '
              f'-J sp_eval --comment "{COMMENT}" -o {LOOP}/logs/eval_%j.out sp/eval.sh {snap}').strip()


def submit_actor(slot, exclude):
    ex = f"--exclude={exclude}" if exclude else ""
    return sh(f'cd {HOME} && sbatch --parsable -p general --gres=gpu:1 -c 2 --mem=8G --time=6:00:00 {ex} '
              f'-J sp_actor_{slot} --comment "{COMMENT}" -o {LOOP}/logs/actor_%j.out sp/actor.sh {slot}').strip()


def main():
    log(f"controller up: reserve {RESERVE} GPUs, at most {MAX_ACTORS} actors, poll {POLL} s")
    last_state = None
    last_eval = [None, 0.0]
    while True:
        js = jobs()
        mine = [j for j in js if j["user"] == ME]
        actors = [j for j in mine if j["name"].startswith("sp_actor_")]
        running = sorted([j for j in actors if j["state"] == "RUNNING"], key=lambda j: j["submit"])
        pending = [j for j in actors if j["state"] == "PENDING"]
        learner = [j for j in mine if j["name"] == "sp_learner" and j["state"] in ("RUNNING", "PENDING", "CONFIGURING")]
        others_waiting = [j for j in js if j["user"] != ME and j["state"] == "PENDING"
                          and j["reason"] not in NOT_WAITING_FOR_US]

        stop = os.path.join(LOOP, "STOP")
        if os.path.exists(stop):
            keep = "keep-learner" in open(stop).read()
            ids = " ".join(j["id"] for j in actors) + ("" if keep else " " + " ".join(j["id"] for j in learner))
            if ids.strip():
                sh(f"scancel {ids}")
            log(f"STOP: cancelled {ids.strip() or 'nothing'}; exiting")
            return

        for j in pending:                      # never queue behind (or ahead of) anyone
            if others_waiting:
                sh(f"scancel {j['id']}")
                log(f"withdrew our pending actor {j['id']} ({len(others_waiting)} other job(s) waiting)")

        if others_waiting and running:
            # free a whole node with the fewest cancellations: take actors from
            # the node where we hold the most GPUs, newest first
            # Prefer a node that cancelling actors can empty completely: one
            # whose every job is an actor of ours (no learner, controller,
            # eval or anyone else's job), the one needing fewest cancellations.
            # Others' jobs often want a whole node (2 GPUs, 8 cores), and an
            # actor beside our learner or controller can never free one
            # (Nov 20: two actors were cancelled for nothing that way).
            on_node = {}
            for j in js:
                if j["state"] == "RUNNING" and j["node"]:
                    on_node.setdefault(j["node"], []).append(j)
            freeable = {n: len(v) for n, v in on_node.items()
                        if all(j["user"] == ME and j["name"].startswith("sp_actor_") for j in v)}
            pool = [j for j in running if j["node"] in freeable]
            if pool:
                victim = min(pool, key=lambda j: (freeable[j["node"]], [-ord(c) for c in j["submit"]]))
            else:
                victim = running[-1]
            sh(f"scancel {victim['id']}")
            who = ", ".join(sorted({f"{j['user']} {j['id']} ({j['reason']})" for j in others_waiting}))
            log(f"yield: cancelled actor {victim['id']} on {victim['node']} for {who}")
            time.sleep(POLL)
            continue

        if not learner:
            log(f"learner not running: submitted {submit_learner()}")

        ns = {k: v for k, v in nodes().items() if v["ok"]}
        others_active = any(j["user"] != ME for j in js)
        reserve = RESERVE if others_active else 0      # the cluster ours alone: use it all
        idle = sorted(k for k, v in ns.items() if v["idle"])
        reserved = idle[-1] if (idle and reserve) else None
        slots_free = sum(min(v["gpu_free"], v["cpu_free"] // 2, v["mem_free"] // 8192)
                         for k, v in ns.items() if k != reserved)
        gpus_free = sum(v["gpu_free"] for v in ns.values())
        if reserve and reserved is None:
            slots_free = min(slots_free, gpus_free - reserve)
        n_act = len(running) + len(pending)
        state = (len(running), len(pending), bool(learner), gpus_free, reserved, len(others_waiting), others_active)
        if state != last_state:
            log(f"actors {len(running)} running / {len(pending)} pending, learner {'up' if learner else 'down'}, "
                f"free GPUs {gpus_free}, reserve {reserve} (node {reserved}), others active {others_active}, "
                f"waiting {len(others_waiting)}")
            last_state = state

        evals = [j for j in mine if j["name"] == "sp_eval"]
        snap = newest_snapshot()
        # The strength check may use any free GPU, the reserve included, as
        # long as nobody is waiting: it is the loop's one real measurement,
        # and while others hold the cluster no slot beyond the reserve opens.
        if (not others_waiting and not evals and gpus_free >= 1 and snap and snap != last_eval[0]
                and time.time() - last_eval[1] > EVAL_EVERY):
            log(f"strength check of {os.path.basename(snap)}: submitted {submit_eval(snap, None)}")
            last_eval[:] = [snap, time.time()]
            slots_free -= 1

        if (not others_waiting and not pending and slots_free > 0 and n_act < MAX_ACTORS
                and os.path.exists(os.path.join(LOOP, "current.ts"))):
            used = {int(j["name"].rsplit("_", 1)[1]) for j in actors}
            slot = next(s for s in range(SLOTS) if s not in used) if len(used) < SLOTS else n_act % SLOTS
            jid = submit_actor(slot, reserved)
            log(f"actor slot {slot}: submitted {jid} ({slots_free} slot(s) free beyond the reserve)")
        time.sleep(POLL)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
