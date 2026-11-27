"""Effect of INT8 dynamic quantisation of the SSL-GRU on VALIDATION windows (cross-check of the edge benchmark).

    python scripts/edge_val_check.py     # results/E6_edge/int8_validation.csv

Also quantises the GRU and the linear head separately, to see which of the two moves the scores.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from celia.edge import load_gru  # noqa: E402
from celia.improve import MARKERS  # noqa: E402
from celia.models import predict_logits  # noqa: E402
from celia.splits import load_split  # noqa: E402
from celia.windows import make_windows  # noqa: E402

PARTS = [("GRU and linear head", {torch.nn.GRU, torch.nn.Linear}), ("GRU only", {torch.nn.GRU}),
         ("linear head only", {torch.nn.Linear})]


def main():
    torch.set_num_threads(1)
    w = make_windows(20, 3, 0, True, "clean")
    i = np.flatnonzero(np.isin(w.column("unit_id"), load_split("splits/split_v1.json")["val"]))
    x, y, m = np.ascontiguousarray(w.x[i]), w.y[i], w.column("marker")[i].astype("U4")

    def macro(s):
        return float(np.mean([roc_auc_score(y[m == k], s[m == k]) for k in MARKERS]))

    rows = []
    for seed in (0, 1, 2):
        ref = predict_logits(load_gru(seed), x, "cpu")
        for name, layers in PARTS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                q = torch.ao.quantization.quantize_dynamic(load_gru(seed), layers, dtype=torch.qint8)
            s = predict_logits(q, x, "cpu")
            rows.append(dict(seed=seed, quantised=name, engine=torch.backends.quantized.engine,
                             val_macro_roc_auc_float32=macro(ref), val_macro_roc_auc_int8=macro(s),
                             change=macro(s) - macro(ref), mean_abs_logit_diff=float(np.abs(s - ref).mean()),
                             logit_correlation=float(np.corrcoef(s, ref)[0, 1])))
    t = pd.DataFrame(rows)
    t.to_csv("results/E6_edge/int8_validation.csv", index=False, float_format="%.6f")
    print(t.groupby("quantised")[["change", "mean_abs_logit_diff"]].mean().to_string())


if __name__ == "__main__":
    main()
