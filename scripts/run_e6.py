"""Run the jobs of scripts/e6_jobs.py in priority order with a few worker processes, until a stop time.

    python scripts/run_e6.py --workers 2 --threads 2 --stop 18:00

Finished jobs (output file exists) are skipped, so the command can be restarted. A job is not started if its
estimate does not fit before the stop time. The machine is kept from idle-sleeping while this runs (Windows).
"""
import argparse
import ctypes
import datetime as dt
import importlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e6_jobs  # noqa: E402

LOGS = ROOT / "results" / "_logs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--stop", required=True, help="HH:MM today")
    a = ap.parse_args()
    stop = dt.datetime.combine(dt.date.today(), dt.time.fromisoformat(a.stop))
    LOGS.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # continuous, system required
    lock = threading.Condition()
    running, failed, skipped = {}, set(), set()

    def say(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(LOGS / "queue.txt", "a") as fh:
            fh.write(line + "\n")

    def pick():
        """Next job to start, 'wait' if one may become ready, or None when nothing is left."""
        importlib.reload(e6_jobs)
        jobs = e6_jobs.jobs()
        done = {j["id"] for j in jobs if (ROOT / j["out"]).exists()}
        if any(j["exclusive"] for j in running.values()):
            return "wait"
        pending = False
        for j in jobs:
            i = j["id"]
            if i in done or i in failed or i in skipped or i in running:
                continue
            if any(d in failed or d in skipped for d in j["deps"]):
                skipped.add(i)
                say(f"skip {i}: dependency not available")
                continue
            if not set(j["deps"]) <= done:
                pending = True
                continue
            if dt.datetime.now() + dt.timedelta(minutes=j["est"]) > stop:
                skipped.add(i)
                say(f"skip {i}: does not fit before {a.stop}")
                continue
            if j["exclusive"] and running:
                return "wait"          # hold the queue until the machine is free
            return j
        return "wait" if (pending and running) else None

    def worker():
        while True:
            with lock:
                j = pick()
                if j is None:
                    return
                if j == "wait":
                    lock.wait(timeout=20)
                    continue
                running[j["id"]] = j
            say(f"start {j['id']}")
            threads = 4 if j["exclusive"] else a.threads
            env = {**os.environ, "PYTHONPATH": str(ROOT), "CELIA_THREADS": str(threads),
                   "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads), "PYTHONUNBUFFERED": "1"}
            t0 = time.time()
            with open(LOGS / f"{j['id']}.log", "w") as fh:
                r = subprocess.run([sys.executable, "-m", *j["args"]], cwd=ROOT, env=env, stdout=fh,
                                   stderr=subprocess.STDOUT)
            ok = r.returncode == 0 and (ROOT / j["out"]).exists()
            with lock:
                running.pop(j["id"])
                if not ok:
                    failed.add(j["id"])
                say(f"{'done' if ok else 'FAILED'} {j['id']} ({(time.time() - t0) / 60:.1f} min)")
                lock.notify_all()
            if not ok:
                say(f"see {LOGS / (j['id'] + '.log')}")

    ws = [threading.Thread(target=worker) for _ in range(a.workers)]
    for w in ws:
        w.start()
    for w in ws:
        w.join()
    (LOGS / "queue_status.json").write_text(json.dumps(dict(failed=sorted(failed), skipped=sorted(skipped))))
    say(f"queue finished; failed={sorted(failed)} skipped={sorted(skipped)}")


if __name__ == "__main__":
    main()
