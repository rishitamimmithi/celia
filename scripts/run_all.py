"""Run every experiment; runs whose metrics.json already exists are skipped, so it can be resumed.

    python scripts/run_all.py [--smoke] [--seeds 0 1 2]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from celia.train import load_config, run  # noqa: E402

GAPS = (0, 3, 6)
MODELS = ("ssl_gru", "scratch_gru", "lightgbm", "slope")
SENS_MODELS = ("ssl_gru", "scratch_gru")


def jobs(seeds):
    for g in GAPS:
        for m in MODELS:
            for s in seeds:
                yield f"configs/e2_gap{g}.yaml", m, s
    for m in SENS_MODELS:
        for s in seeds:
            yield "configs/sens_old_gap0.yaml", m, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--results-dir", default="results")
    a = ap.parse_args()
    todo = list(jobs(a.seeds))
    t0, done, skipped = time.time(), 0, 0
    for i, (cfg_path, model, seed) in enumerate(todo, 1):
        cfg = load_config(cfg_path)
        sub = "_smoke" if a.smoke else ""
        f = Path(a.results_dir) / sub / cfg["experiment"] / model / f"seed{seed}" / "metrics.json"
        if f.exists():
            skipped += 1
            continue
        print(f"\n=== run {i}/{len(todo)}  elapsed {(time.time() - t0) / 60:.1f} min")
        run(cfg, model, seed, a.smoke, a.results_dir)
        done += 1
    print(f"\nfinished: {done} run, {skipped} skipped (already done), {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
