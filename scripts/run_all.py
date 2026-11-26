"""Run every experiment in priority order; runs whose metrics.json already exists are skipped (resumable).

    python scripts/run_all.py [--smoke] [--seeds 0 1 2]

Groups (results/main_table.csv and figures/gap_sweep.png are refreshed after each one):
  1. gap 0   marker_prior, slope, lightgbm, scratch_gru, ssl_gru
  2. gap 3   ssl_gru, scratch_gru, lightgbm, slope, marker_prior
  3. gap 6   same
  4. sensitivity, label_policy=old, gap 0: ssl_gru, scratch_gru   (last, can be stopped)
"""
import argparse
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from celia.train import load_config, run  # noqa: E402
import summarize  # noqa: E402

GROUPS = [
    ("gap 0 (main)", "configs/e2_gap0.yaml", ("marker_prior", "slope", "lightgbm", "scratch_gru", "ssl_gru")),
    ("gap 3", "configs/e2_gap3.yaml", ("ssl_gru", "scratch_gru", "lightgbm", "slope", "marker_prior")),
    ("gap 6", "configs/e2_gap6.yaml", ("ssl_gru", "scratch_gru", "lightgbm", "slope", "marker_prior")),
    ("sensitivity (old labels, gap 0)", "configs/sens_old_gap0.yaml", ("ssl_gru", "scratch_gru")),
]
# rough seconds per run measured on the dev laptop (CPU, 4 threads); only used for the printed ETAs
EST = {"ssl_gru": 660, "scratch_gru": 240, "lightgbm": 15, "slope": 10, "marker_prior": 8}
EST_OLD = {"ssl_gru": 800, "scratch_gru": 400}


def result_file(results_dir, smoke, cfg, model, seed):
    return Path(results_dir) / ("_smoke" if smoke else "") / cfg["experiment"] / model / f"seed{seed}" / "metrics.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--results-dir", default="results")
    a = ap.parse_args()

    plan = []
    for name, cfg_path, models in GROUPS:
        cfg = load_config(cfg_path)
        est = EST_OLD if cfg["data"]["label_policy"] == "old" else EST
        runs = [(cfg, m, s) for m in models for s in a.seeds]
        todo = [r for r in runs if not result_file(a.results_dir, a.smoke, *r).exists()]
        plan.append((name, todo, sum(est[m] for _, m, _ in todo)))
    t_clock = datetime.now()
    print("expected finish times (rough, from earlier timings):")
    for name, todo, secs in plan:
        t_clock += timedelta(seconds=secs)
        print(f"  {name:34s} {len(todo):2d} runs to do  ->  {t_clock:%a %H:%M}")
    sys.stdout.flush()

    t0 = time.time()
    for name, todo, _ in plan:
        print(f"\n##### GROUP: {name} ({len(todo)} runs) at {datetime.now():%H:%M}", flush=True)
        for i, (cfg, model, seed) in enumerate(todo, 1):
            print(f"\n=== {name}: run {i}/{len(todo)}  elapsed {(time.time() - t0) / 60:.1f} min", flush=True)
            run(cfg, model, seed, a.smoke, a.results_dir)
        if not a.smoke:
            summarize.main(a.results_dir)
        print(f"##### GROUP DONE: {name} at {datetime.now():%a %H:%M}  "
              f"(elapsed {(time.time() - t0) / 60:.1f} min)", flush=True)
    print(f"\nfinished all groups in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
