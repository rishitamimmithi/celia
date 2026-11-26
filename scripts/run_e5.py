"""Run improvement variants as separate processes, a few at a time; finished runs (val.json exists) are skipped.

    python scripts/run_e5.py --variants gru_z gru_base --seeds 0 1 2 [--gap 0] [--workers 2]
"""
import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from celia.improve import VARIANTS, experiment_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--gap", type=int, default=0)
    ap.add_argument("--hist", type=int, default=20)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    base = experiment_dir(a.gap, str(ROOT / "results"), a.hist)
    base.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(v, s) for v in a.variants for s in a.seeds if not (base / v / f"seed{s}" / "val.json").exists()]
    print(f"{len(jobs)} runs to do", flush=True)
    log = open(base.parent / "run_e5.log", "a")

    def go(job):
        v, s = job
        t0 = time.time()
        r = subprocess.run([sys.executable, "-m", "celia.improve", "--variant", v, "--seed", str(s), "--gap",
                            str(a.gap), "--hist", str(a.hist)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
        print(f"{time.strftime('%H:%M')} done {v} seed{s} rc={r.returncode} ({time.time() - t0:.0f}s)", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(go, jobs))
    print("finished", flush=True)


if __name__ == "__main__":
    main()
