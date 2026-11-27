"""Edge-readiness benchmark on the laptop CPU (a proxy only: no Raspberry Pi deployment was performed).

    python -m celia.edge

Models: improved LightGBM, SSL-GRU (float32, PyTorch), SSL-GRU with INT8 dynamic quantisation, and the float32
SSL-GRU exported to ONNX (run with onnxruntime). Every latency path starts from a raw [batch, 20, 2] window
array, so it includes feature computation (LightGBM) or input normalisation (GRU). One thread; median of 200
timed runs after a warm-up. The test-set effect of quantisation and export is measured on all three seeds.
"""
from __future__ import annotations

import json
import os
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import baselines
from .e6 import CKPT, HUH7_RUNS, _base, _codes, _test_block, _write
from .improve import MARKERS
from .models import GRUClassifier, predict_logits
from .splits import load_split
from .windows import make_windows

LABEL = "laptop CPU proxy; Raspberry Pi deployment not performed"
EDGE = Path("data/cache/models/edge")
OUT = Path("results/E6_edge")
RUNS, WARMUP = 200, 20


class FromRaw(nn.Module):
    """Normalisation (Huh7 train statistics) + GRU, so that every runtime takes raw windows."""

    def __init__(self, net, mean, std):
        super().__init__()
        self.net = net
        self.register_buffer("mean", mean.float())
        self.register_buffer("std", std.float())

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def load_gru(seed: int) -> FromRaw:
    c = torch.load(CKPT / f"ssl_base_seed{seed}.pt", weights_only=True)
    net = GRUClassifier(2, c["hidden"])
    net.load_state_dict(c["state"])
    return FromRaw(net, c["mean"], c["std"]).eval()


def quantise(model: FromRaw) -> nn.Module:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return torch.ao.quantization.quantize_dynamic(model, {nn.GRU, nn.Linear}, dtype=torch.qint8)


def export_onnx(model: FromRaw, path: Path):
    import onnxruntime as ort

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(model, (torch.zeros(2, 20, 2),), str(path), input_names=["x"], output_names=["logit"],
                          dynamic_axes={"x": {0: "batch"}, "logit": {0: "batch"}}, dynamo=False, opset_version=17)
    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def median_ms(fn, x) -> tuple[float, float]:
    for _ in range(WARMUP):
        fn(x)
    t = np.empty(RUNS)
    for i in range(RUNS):
        t0 = time.perf_counter()
        fn(x)
        t[i] = time.perf_counter() - t0
    return float(np.median(t) * 1000), float(np.percentile(t, 95) * 1000)


def main() -> None:
    import lightgbm as lgb

    torch.set_num_threads(1)
    EDGE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    w = make_windows(20, 3, 0, True, "clean")
    split = load_split("splits/split_v1.json")
    unit = w.column("unit_id")
    idx = {k: np.flatnonzero(np.isin(unit, split[k])) for k in ("val", "test")}
    x_val = np.ascontiguousarray(w.x[idx["val"]])
    x_test = np.ascontiguousarray(w.x[idx["test"]])
    m_test = w.column("marker")[idx["test"]].astype("U4")
    del w

    # accuracy of every runtime, three seeds, test windows
    acc: dict = {}
    for seed in (0, 1, 2):
        ref = dict(np.load(HUH7_RUNS / "E5_improve" / "variants" / "ssl_base" / f"seed{seed}" / "scores.npz"))
        assert (ref["m_test"] == m_test).all()
        fp = load_gru(seed)
        torch.save(fp.state_dict(), EDGE / f"ssl_gru_fp32_seed{seed}.pt")
        q = quantise(fp)
        torch.save(q.state_dict(), EDGE / f"ssl_gru_int8_seed{seed}.pt")
        sess = export_onnx(fp, EDGE / f"ssl_gru_seed{seed}.onnx")
        scores = {
            "fp32": predict_logits(fp, x_test, "cpu"),
            "int8": predict_logits(q, x_test, "cpu"),
            "onnx": np.concatenate([sess.run(None, {"x": x_test[i:i + 8192]})[0]
                                    for i in range(0, len(x_test), 8192)]),
        }
        # Platt calibration must come from each runtime's own validation scores
        val = {"fp32": predict_logits(fp, x_val, "cpu"), "int8": predict_logits(q, x_val, "cpu")}
        for kind, s in scores.items():
            ev = _test_block(ref["y_val"], val["int8" if kind == "int8" else "fp32"], ref["y_test"], s, m_test,
                             float(ref["base_rate"]))
            acc.setdefault(kind, []).append(dict(
                roc=float(np.mean([ev["per_marker"][m]["roc_auc"] for m in MARKERS])),
                max_abs_diff=float(np.abs(s - scores["fp32"]).max())))
            if kind == "int8":
                out = _base("E6_edge", "ssl_gru_int8", seed, note=f"INT8 dynamic quantisation; {LABEL}")
                out["test"] = ev
                _write("E6_edge", "ssl_gru_int8", seed, out)
        s = np.load(HUH7_RUNS / "E5_improve" / "variants" / "lgb_rich_z_marker" / f"seed{seed}" / "scores.npz")
        t = _test_block(s["y_val"], s["score_val"], s["y_test"], s["score_test"], s["m_test"], float(s["base_rate"]))
        acc.setdefault("lgb", []).append(dict(
            roc=float(np.mean([t["per_marker"][m]["roc_auc"] for m in MARKERS])), max_abs_diff=0.0))
        print(f"seed {seed} accuracy done", flush=True)

    # latency and size, seed 0, one thread
    booster = lgb.Booster(model_file=str(CKPT / "lgb_rich_z_marker_seed0.txt"))
    floor = json.loads((CKPT / "lgb_rich_z_marker_seed0.json").read_text())["z_floor"]
    fp = load_gru(0)
    q = quantise(fp)
    sess = export_onnx(fp, EDGE / "ssl_gru_seed0.onnx")
    rng = np.random.default_rng(0)
    pick = rng.choice(len(x_test), 1024, replace=False)
    batch, codes = x_test[pick], _codes(m_test[pick])

    def lgb_fn(x):
        return booster.predict(baselines.features_v2(x, floor, codes[:len(x)]), raw_score=True, num_threads=1)

    def torch_fn(model):
        def f(x):
            with torch.inference_mode():
                return model(torch.from_numpy(x))
        return f

    runtimes = [
        ("lgb", "Improved LightGBM", "LightGBM text model", lgb_fn, CKPT / "lgb_rich_z_marker_seed0.txt"),
        ("fp32", "SSL-GRU float32", "PyTorch state_dict", torch_fn(fp), EDGE / "ssl_gru_fp32_seed0.pt"),
        ("int8", "SSL-GRU INT8 (dynamic)", "PyTorch quantised state_dict", torch_fn(q),
         EDGE / "ssl_gru_int8_seed0.pt"),
        ("onnx", "SSL-GRU float32 ONNX", "ONNX, onnxruntime", lambda x: sess.run(None, {"x": x}),
         EDGE / "ssl_gru_seed0.onnx"),
    ]
    rows = []
    for key, name, fmt, fn, path in runtimes:
        one, one95 = median_ms(fn, batch[:1])
        big, big95 = median_ms(fn, batch)
        r = np.array([a["roc"] for a in acc[key]])
        ref = np.array([a["roc"] for a in acc["fp32"]])
        rows.append(dict(model=name, format=fmt, size_kb=round(path.stat().st_size / 1024, 1),
                         latency_1_window_ms_median=round(one, 4), latency_1_window_ms_p95=round(one95, 4),
                         latency_batch1024_ms_median=round(big, 3), latency_batch1024_ms_p95=round(big95, 3),
                         test_macro_roc_auc_mean=round(float(r.mean()), 5),
                         test_macro_roc_auc_sd=round(float(r.std(ddof=1)), 5),
                         roc_auc_change_vs_ssl_gru_fp32=("" if key == "lgb" else round(float((r - ref).mean()), 6)),
                         max_abs_logit_diff_vs_fp32=("" if key == "lgb" else
                                                     float(f"{max(a['max_abs_diff'] for a in acc[key]):.3g}")),
                         note=LABEL))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "edge_table.csv", index=False)
    (OUT / "environment.json").write_text(json.dumps(dict(
        label=LABEL, processor=platform.processor(), system=platform.platform(), threads=1, timed_runs=RUNS,
        warmup=WARMUP, torch=torch.__version__, logical_cpus=os.cpu_count()), indent=1))
    print(table.drop(columns="note").to_string(index=False))
    print(LABEL)


if __name__ == "__main__":
    main()
