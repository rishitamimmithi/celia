"""Job list of the multi-cell-line / new-model round, in priority order. scripts/run_e6.py re-reads this file
before it picks the next job.

Each job: id, python module arguments, output file that marks it done, estimated minutes, dependencies (ids),
exclusive (runs alone, for timing measurements).
"""
import datetime as dt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
CK = "data/cache/e6_huh7/E5_improve/variants"
VARIANT = {"lgb": "lgb_rich_z_marker", "ssl": "ssl_base", "scratch": "gru_base"}
KEY = {"lgb": "improved_lgbm", "ssl": "ssl_gru", "scratch": "scratch_gru"}
EST_HUH7 = {"lgb": 2, "ssl": 14, "scratch": 6}
EST_A549 = {"lgb": 5, "ssl": 25, "scratch": 18}


def job(i, args, out, est, deps=(), exclusive=False):
    return dict(id=i, args=args, out=out, est=est, deps=list(deps), exclusive=exclusive)


def jobs() -> list:
    j = []
    # P1: recreate Huh7 models with saved weights, score A549, train the A549 reference
    for m in ("lgb", "ssl", "scratch"):
        for s in SEEDS:
            j.append(job(f"p1_huh7_{m}_{s}", ["celia.e6", "huh7", "--model", m, "--seed", str(s)],
                         f"{CK}/{VARIANT[m]}/seed{s}/val.json", EST_HUH7[m]))
    for m in ("lgb", "ssl", "scratch"):
        for s in SEEDS:
            j.append(job(f"p1_transfer_{m}_{s}", ["celia.e6", "transfer", "--model", m, "--seed", str(s)],
                         f"results/E6_a549_transfer/{KEY[m]}/seed{s}/metrics.json", 4, [f"p1_huh7_{m}_{s}"]))
    # seed by seed, so that a complete set of models exists as early as possible
    for s in SEEDS:
        for m in ("lgb", "scratch", "ssl"):
            j.append(job(f"p1_a549_{m}_{s}", ["celia.e6", "a549", "--model", m, "--seed", str(s)],
                         f"results/E6_a549_ref/{KEY[m]}/seed{s}/metrics.json", EST_A549[m]))
    # P4: selective state-space core
    for s in SEEDS:
        j.append(job(f"p4_ssm_{s}", ["celia.e6", "arch", "--model", "ssm", "--seed", str(s)],
                     f"results/E6_ssm/selective_ssm/seed{s}/metrics.json", 30))
    # P5: bio-informed pretraining, seed by seed so that every variant gets a seed early
    for s in SEEDS:
        for v in ("bio_multi", "bio_multi_sign", "bio_full"):
            j.append(job(f"p5_{v}_{s}", ["celia.biossl", "run", "--variant", v, "--seed", str(s)],
                         f"results/E6_biossl/variants/{v}/seed{s}/val.json", 18))
    # P6: continuous-time GRU, lowest priority, two seeds
    for s in (0, 1):
        j.append(job(f"p6_ode_{s}", ["celia.e6", "arch", "--model", "ode", "--seed", str(s)],
                     f"results/E6_ode/ode_rnn/seed{s}/metrics.json", 22))
    # P3: latency and size benchmark. It needs the machine to itself, so it is listed once everything else is
    # done (or from 16:00 at the latest, when it holds the queue until the machine is free)
    others_done = all((ROOT / x["out"]).exists() for x in j)
    if others_done or dt.datetime.now().time() >= dt.time(16, 0):
        j.insert(0 if not others_done else len(j),
                 job("p3_edge", ["celia.edge"], "results/E6_edge/environment.json", 10,
                     [f"p1_huh7_ssl_{s}" for s in SEEDS], exclusive=True))
    return j
