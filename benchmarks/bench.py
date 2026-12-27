"""Reproducible parity verifier and pure-Python vs Rust benchmark harness."""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from adapter import FamineSightClient  # noqa: E402

MASK64 = (1 << 64) - 1
MAD_SCALE = 1.4826
PARITY_TOL = 1e-6
SIMPLEX_TOL = 1e-6

SOURCES = [
    ("AcledConflict", 1.0),
    ("WfpFoodPrice", 1.0),
    ("ChirpsRainfall", -1.0),
    ("NdviVegetation", -1.0),
    ("UnhcrDisplacement", 1.0),
    ("IpcPhase", 1.0),
    ("FsnauMortality", 1.0),
]
SOURCE_POLARITY = dict(SOURCES)
SOURCE_COUNT = len(SOURCES)


class SplitMix64:
    """Exact 64-bit SplitMix64 PRNG matching `src/rng.rs`."""

    def __init__(self, seed: int) -> None:
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def next_f64_unit(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / float(1 << 53))

    def next_f64_range(self, lo: float, hi: float) -> float:
        u = self.next_f64_unit()
        span = hi - lo
        if math.isfinite(span):
            return lo + span * u
        return lo * (1.0 - u) + hi * u

    def next_usize_bounded(self, bound: int) -> int:
        if bound <= 1:
            return 0
        threshold = ((1 << 64) - bound) % bound
        while True:
            r = self.next_u64()
            if r >= threshold:
                return r % bound


def median_sorted(values: list[float]) -> float:
    n = len(values)
    mid = n // 2
    if n % 2 == 1:
        return values[mid]
    a, b = values[mid - 1], values[mid]
    if (a < 0.0) != (b < 0.0):
        return a * 0.5 + b * 0.5
    return a + 0.5 * (b - a)


def median_and_mad(values: list[float]) -> tuple[float, float]:
    s = sorted(values)
    med = median_sorted(s)
    abs_devs = sorted(abs(x - med) for x in s)
    return med, median_sorted(abs_devs)


def fuse_region_py(
    region: str,
    observations: list[dict[str, Any]],
    cfg: dict[str, float],
) -> list[dict[str, Any]]:
    by_source: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    for obs in observations:
        by_source[obs["source"]].append((int(obs["step"]), float(obs["value"]), float(obs["confidence"])))

    by_step: dict[int, list[tuple[str, float, float]]] = defaultdict(list)
    eps = cfg["epsilon"]
    for source, polarity in SOURCES:
        bucket = by_source.get(source)
        if not bucket:
            continue
        med, mad = median_and_mad([v for _, v, _ in bucket])
        denom = MAD_SCALE * mad + eps
        for step, val, conf in bucket:
            z = polarity * ((val - med) / denom)
            by_step[step].append((source, z, conf))

    min_step = min(by_step)
    max_step = max(by_step)
    max_span = int(cfg.get("max_timeline_span", 100000))
    if max_step - min_step > max_span:
        raise ValueError(f"time-step gap {max_step - min_step} exceeds max_timeline_span {max_span}")
    state = 0.0
    var = cfg["initial_variance"]
    p_noise = cfg["process_noise"]
    r_base = cfg["obs_noise_base"]
    out: list[dict[str, Any]] = []

    for step in range(min_step, max_step + 1):
        s_pred = state
        p_pred = var + p_noise
        used = 0
        seen: set[str] = set()
        entries = by_step.get(step)
        if entries:
            for source, z, conf in entries:
                r = r_base / max(conf, eps)
                if not math.isfinite(r):
                    continue
                used += 1
                seen.add(source)
                gain = p_pred / (p_pred + r)
                s_pred += gain * (z - s_pred)
                p_pred = max((1.0 - gain) * p_pred, 0.0)
        state = s_pred
        var = p_pred
        out.append(
            {
                "region": region,
                "step": step,
                "stress_index": state,
                "variance": var,
                "observations_used": used,
                "missing_sources": SOURCE_COUNT - len(seen),
            }
        )
    return out


def avg_path_length(n: int) -> float:
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    harmonic = sum(1.0 / i for i in range(1, n))
    return 2.0 * harmonic - (2.0 * (n - 1) / n)


def build_iso_node(
    data: list[list[float]],
    indices: list[int],
    n_features: int,
    depth: int,
    height_limit: int,
    rng: SplitMix64,
) -> tuple[Any, ...]:
    if depth >= height_limit or len(indices) <= 1:
        return (True, len(indices))

    candidates: list[tuple[int, float, float]] = []
    first_row = data[indices[0]]
    for feat in range(n_features):
        min_v = max_v = first_row[feat]
        for idx in indices[1:]:
            v = data[idx][feat]
            if v < min_v:
                min_v = v
            if v > max_v:
                max_v = v
        if max_v > min_v:
            candidates.append((feat, min_v, max_v))
    if not candidates:
        return (True, len(indices))

    split_feat, min_v, max_v = candidates[rng.next_usize_bounded(len(candidates))]
    raw_split = rng.next_f64_range(min_v, max_v)
    split_val = raw_split if (min_v < raw_split <= max_v) else max_v

    left: list[int] = []
    right: list[int] = []
    for idx in indices:
        if data[idx][split_feat] < split_val:
            left.append(idx)
        else:
            right.append(idx)
    if not left or not right:
        return (True, len(indices))

    left_node = build_iso_node(data, left, n_features, depth + 1, height_limit, rng)
    right_node = build_iso_node(data, right, n_features, depth + 1, height_limit, rng)
    return (False, split_feat, split_val, left_node, right_node)


def iso_path_length(node: tuple[Any, ...], point: list[float]) -> float:
    depth = 0.0
    cur = node
    while not cur[0]:
        depth += 1.0
        cur = cur[3] if point[cur[1]] < cur[2] else cur[4]
    return depth + avg_path_length(cur[1])


def isolation_forest_py(
    data: list[list[float]],
    query: list[list[float]],
    n_trees: int,
    sample_size: int,
    seed: int,
) -> list[float]:
    n_features = len(data[0])
    eff = min(sample_size, len(data))
    height_limit = 0 if eff <= 1 else math.ceil(math.log2(eff))
    norm = avg_path_length(eff)
    rng = SplitMix64(seed)
    all_idx = list(range(len(data)))
    trees: list[tuple[Any, ...]] = []
    n_all = len(all_idx)
    for _ in range(n_trees):
        for i in range(eff):
            j = i + rng.next_usize_bounded(n_all - i)
            all_idx[i], all_idx[j] = all_idx[j], all_idx[i]
        trees.append(build_iso_node(data, all_idx[:eff], n_features, 0, height_limit, rng))
    if norm <= 0.0:
        return [0.0 for _ in query]
    scores: list[float] = []
    for pt in query:
        mean_h = sum(iso_path_length(t, pt) for t in trees) / n_trees
        scores.append(max(0.0, min(1.0, math.pow(2.0, -mean_h / norm))))
    return scores


def softmax_stable_py(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def stress_to_ipc_phase(stress: float) -> int:
    if stress < -0.5:
        return 1
    if stress < 0.5:
        return 2
    if stress < 1.5:
        return 3
    if stress < 2.5:
        return 4
    return 5


def build_lagged_features_py(states: list[dict[str, Any]], lag_window: int) -> list[list[float]]:
    rows: list[list[float]] = []
    for end in range(lag_window - 1, len(states)):
        start = end + 1 - lag_window
        row = [states[i]["stress_index"] for i in range(start, end + 1)]
        cur = states[end]
        delta = cur["stress_index"] - states[end - 1]["stress_index"] if lag_window >= 2 else 0.0
        row.append(cur["variance"])
        row.append(delta)
        row.append(cur["missing_sources"] / SOURCE_COUNT)
        rows.append(row)
    return rows


def softmax_fit_predict_py(
    train_x: list[list[float]],
    train_y: list[int],
    query_x: list[list[float]],
    cfg: dict[str, Any],
) -> list[list[float]]:
    d = len(train_x[0])
    counts = [0] * 5
    for y in train_y:
        counts[y - 1] += 1
    active = sum(1 for c in counts if c > 0)
    n = float(len(train_x))
    if cfg["use_class_weights"]:
        class_w = [n / (active * c) if c > 0 else 0.0 for c in counts]
    else:
        class_w = [1.0] * 5
    inv_w = 1.0 / max(sum(class_w[y - 1] for y in train_y), 1.0)
    lr = cfg["learning_rate"]
    lam = cfg["l2_lambda"]

    weights = [0.0] * (5 * d)
    bias = [0.0] * 5
    for _ in range(cfg["epochs"]):
        grad_w = [0.0] * (5 * d)
        grad_b = [0.0] * 5
        for row, label in zip(train_x, train_y):
            logits = [bias[k] + sum(weights[k * d + j] * row[j] for j in range(d)) for k in range(5)]
            probs = softmax_stable_py(logits)
            target = label - 1
            sw = class_w[target]
            for k in range(5):
                err = (probs[k] - (1.0 if k == target else 0.0)) * sw
                grad_b[k] += err
                off = k * d
                for j in range(d):
                    grad_w[off + j] += err * row[j]
        for k in range(5):
            bias[k] -= lr * (grad_b[k] * inv_w)
            off = k * d
            for j in range(d):
                g = grad_w[off + j] * inv_w + lam * weights[off + j]
                weights[off + j] -= lr * g

    out: list[list[float]] = []
    for row in query_x:
        logits = [bias[k] + sum(weights[k * d + j] * row[j] for j in range(d)) for k in range(5)]
        out.append(softmax_stable_py(logits))
    return out


def classify_alert_py(probs: list[float], anomaly_score: float, policy: dict[str, float]) -> str:
    expected_phase = sum((k + 1) * probs[k] for k in range(5))
    norm_ipc = max(0.0, min(1.0, (expected_phase - 1.0) / 4.0))
    severe_mass = max(0.0, min(1.0, probs[3] + probs[4]))
    risk = max(0.0, min(1.0, 0.6 * norm_ipc + 0.4 * anomaly_score))
    if risk >= policy["catastrophe_threshold"]:
        level = "Catastrophe"
    elif risk >= policy["emergency_threshold"]:
        level = "Emergency"
    elif risk >= policy["warning_threshold"]:
        level = "Warning"
    elif risk >= policy["watch_threshold"]:
        level = "Watch"
    else:
        level = "Normal"
    if severe_mass >= policy["severe_ipc_prob_threshold"] and level in ("Normal", "Watch"):
        level = "Warning"
    return level


def run_pipeline_py(
    observations: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    explicit_labels: dict[tuple[str, int], int] = {}
    for obs in observations:
        grouped[obs["region"]].append(obs)
        if obs["source"] == "IpcPhase":
            explicit_labels[(obs["region"], int(obs["step"]))] = int(obs["value"])

    fused: dict[str, list[dict[str, Any]]] = {}
    train_x: list[list[float]] = []
    train_y: list[int] = []
    query_items: list[tuple[str, list[float]]] = []
    lag_window = cfg["forecast"]["lag_window"]

    for region in sorted(grouped):
        states = fuse_region_py(region, grouped[region], cfg["fusion"])
        fused[region] = states
        rows = build_lagged_features_py(states, lag_window)
        offset = lag_window - 1
        for i, row in enumerate(rows):
            st = states[offset + i]
            label = explicit_labels.get((region, st["step"]), stress_to_ipc_phase(st["stress_index"]))
            if i + 1 == len(rows):
                query_items.append((region, row))
            train_x.append(row)
            train_y.append(label)

    q_rows = [r for _, r in query_items]
    scores = isolation_forest_py(
        train_x,
        q_rows,
        cfg["anomaly"]["n_trees"],
        cfg["anomaly"]["sample_size"],
        cfg["anomaly"]["seed"],
    )
    probs_list = softmax_fit_predict_py(train_x, train_y, q_rows, cfg["forecast"])

    forecasts: dict[str, dict[str, Any]] = {}
    for (region, _), probs, anom in zip(query_items, probs_list, scores):
        forecasts[region] = {
            "region": region,
            "horizon_steps": cfg["forecast"]["horizon_steps"],
            "ipc_probs": probs,
            "anomaly_score": anom,
            "alert_level": classify_alert_py(probs, anom, cfg["policy"]),
        }
    return {"advisory_only": True, "forecasts": forecasts}


def generate_dataset(regions: int, steps: int, seed: int = 1337) -> list[dict[str, Any]]:
    rng = SplitMix64(seed)
    observations: list[dict[str, Any]] = []
    for r in range(regions):
        region = f"REG-{r:02d}"
        severity = (r % 5) * 0.35
        for step in range(steps):
            trend = step / max(steps - 1, 1)
            for source, _ in SOURCES:
                noise = (rng.next_f64_unit() - 0.5) * 2.0
                if source == "IpcPhase":
                    raw_phase = 1 + int(min(4.0, max(0.0, severity + trend * 2.5 + noise * 0.6)))
                    val = float(raw_phase)
                elif source == "ChirpsRainfall":
                    val = max(0.0, 90.0 - 45.0 * trend - 10.0 * severity + noise * 12.0)
                elif source == "NdviVegetation":
                    val = max(0.05, min(0.95, 0.72 - 0.3 * trend - 0.08 * severity + noise * 0.05))
                elif source == "AcledConflict":
                    val = max(0.0, 4.0 + 18.0 * trend + 6.0 * severity + noise * 4.0)
                elif source == "WfpFoodPrice":
                    val = 100.0 + 65.0 * trend + 15.0 * severity + noise * 8.0
                elif source == "UnhcrDisplacement":
                    val = max(0.0, 500.0 + 1800.0 * trend + 400.0 * severity + noise * 200.0)
                else:
                    val = max(0.0, 0.2 + 1.4 * trend + 0.5 * severity + noise * 0.25)
                conf = 0.4 + 0.6 * rng.next_f64_unit()
                observations.append(
                    {
                        "region": region,
                        "step": step,
                        "source": source,
                        "value": round(val, 6),
                        "confidence": round(conf, 6),
                    }
                )
    return observations


def default_cfg(epochs: int = 20, n_trees: int = 100) -> dict[str, Any]:
    return {
        "fusion": {
            "process_noise": 0.05,
            "obs_noise_base": 0.5,
            "initial_variance": 1.0,
            "epsilon": 1e-6,
            "max_timeline_span": 100000,
        },
        "anomaly": {"n_trees": n_trees, "sample_size": 256, "seed": 42},
        "forecast": {
            "lag_window": 3,
            "horizon_steps": 1,
            "l2_lambda": 0.1,
            "learning_rate": 0.1,
            "epochs": epochs,
            "use_class_weights": True,
        },
        "policy": {
            "watch_threshold": 0.45,
            "warning_threshold": 0.62,
            "emergency_threshold": 0.78,
            "catastrophe_threshold": 0.90,
            "severe_ipc_prob_threshold": 0.35,
            "allow_automated_action": False,
            "allow_network_dispatch": False,
        },
    }


def verify_parity(client: FamineSightClient) -> dict[str, float]:
    # 0. Reference-implementation edge-case guards.
    assert median_sorted([-1e308, 1e308]) == 0.0, "median_sorted overflowed on opposite signs"
    span_cfg = {**default_cfg()["fusion"], "max_timeline_span": 5}
    span_ok = [
        {"region": "SPAN", "step": 0, "source": "AcledConflict", "value": 1.0, "confidence": 0.9},
        {"region": "SPAN", "step": 5, "source": "AcledConflict", "value": 2.0, "confidence": 0.9},
    ]
    assert len(fuse_region_py("SPAN", span_ok, span_cfg)) == 6
    span_too_wide = [span_ok[0], {**span_ok[1], "step": 6}]
    try:
        fuse_region_py("SPAN", span_too_wide, span_cfg)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError when step gap exceeds max_timeline_span")

    # 1. Fusion parity (includes missing steps and zero-MAD source).
    obs = generate_dataset(4, 15, seed=7)
    obs = [o for o in obs if not (o["region"] == "REG-01" and o["step"] == 5)]
    for o in obs:
        if o["region"] == "REG-02" and o["source"] == "AcledConflict":
            o["value"] = 5.0
    cfg = default_cfg(epochs=40, n_trees=64)
    rs_fuse = client.fuse(obs, config=cfg["fusion"], threads=4)
    rs_fuse_t1 = client.fuse(obs, config=cfg["fusion"], threads=1)
    assert rs_fuse == rs_fuse_t1, "fusion output differed between threads=1 and threads=4"

    max_fuse_err = 0.0
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in obs:
        grouped[o["region"]].append(o)
    for region, region_obs in grouped.items():
        py_states = fuse_region_py(region, region_obs, cfg["fusion"])
        rs_states = rs_fuse["fused"][region]
        assert len(py_states) == len(rs_states)
        for p_st, r_st in zip(py_states, rs_states):
            max_fuse_err = max(
                max_fuse_err,
                abs(p_st["stress_index"] - r_st["stress_index"]),
                abs(p_st["variance"] - r_st["variance"]),
            )
    assert max_fuse_err <= PARITY_TOL, f"fusion parity failed: max_err={max_fuse_err}"

    # 2. Isolation Forest parity (exact SplitMix64 match).
    pts = [[i * 0.1, math.sin(i * 0.3)] for i in range(40)] + [[9.0, -7.0]]
    rs_anom = client.anomaly(pts, query=pts, config=cfg["anomaly"])
    py_anom = isolation_forest_py(pts, pts, cfg["anomaly"]["n_trees"], cfg["anomaly"]["sample_size"], cfg["anomaly"]["seed"])
    max_anom_err = max(abs(a - b) for a, b in zip(py_anom, rs_anom["scores"]))
    assert max_anom_err <= PARITY_TOL, f"anomaly parity failed: max_err={max_anom_err}"

    # 3. Direct softmax parity.
    tx = [[-2.0, 0.2], [-1.5, 0.1], [0.0, 0.3], [0.2, 0.4], [1.8, 0.5], [2.4, 0.6]]
    ty = [1, 1, 3, 3, 5, 5]
    qx = [[-2.2, 0.1], [0.1, 0.35], [2.5, 0.55]]
    rs_fc = client.forecast_direct(tx, ty, qx, config=cfg["forecast"])
    py_fc = softmax_fit_predict_py(tx, ty, qx, cfg["forecast"])
    max_fc_err = 0.0
    for p_row, r_row in zip(py_fc, rs_fc["probabilities"]):
        assert abs(sum(r_row) - 1.0) <= SIMPLEX_TOL
        assert all(0.0 <= v <= 1.0 for v in r_row)
        max_fc_err = max(max_fc_err, *(abs(a - b) for a, b in zip(p_row, r_row)))
    assert max_fc_err <= PARITY_TOL, f"forecast parity failed: max_err={max_fc_err}"

    return {
        "max_fusion_abs_err": max_fuse_err,
        "max_anomaly_abs_err": max_anom_err,
        "max_forecast_abs_err": max_fc_err,
    }


def render_markdown(report: dict[str, Any]) -> str:
    b = report["benchmark"]
    p = report["parity"]
    return (
        "# famineSight Benchmark Summary\n\n"
        f"- **Dataset:** {b['regions']} regions x {b['steps_per_region']} steps x "
        f"{b['sources_per_step']} sources = `{b['total_observations']:,}` observations\n"
        f"- **Config:** `n_trees={b['n_trees']}`, `sample_size={b['sample_size']}`, "
        f"`epochs={b['epochs']}`, `lag_window={b['lag_window']}`\n"
        f"- **Host:** `{report['environment']['platform']}` / Python `{report['environment']['python']}`\n\n"
        "| Implementation | Wall-Clock (ms) | Throughput (obs/sec) | Speedup vs Python |\n"
        "| --- | ---: | ---: | ---: |\n"
        f"| Pure-Python baseline | {b['python_wall_ms']:.2f} | {b['python_throughput_obs_per_sec']:,.0f} | 1.00x |\n"
        f"| Rust binary (subprocess e2e) | {b['rust_subprocess_wall_ms']:.2f} | {b['rust_subprocess_throughput_obs_per_sec']:,.0f} | {b['speedup_subprocess_vs_python']:.2f}x |\n"
        f"| Rust engine (internal) | {b['rust_engine_ms']:.2f} | {b['rust_engine_throughput_obs_per_sec']:,.0f} | {b['speedup_engine_vs_python']:.2f}x |\n\n"
        "## Parity Verification (`<= 1e-6`)\n\n"
        f"- Max fusion abs error: `{p['max_fusion_abs_err']:.3e}`\n"
        f"- Max anomaly abs error: `{p['max_anomaly_abs_err']:.3e}`\n"
        f"- Max forecast abs error: `{p['max_forecast_abs_err']:.3e}`\n"
        f"- Max full-workload forecast abs error: `{p['max_full_forecast_abs_err']:.3e}`\n"
        f"- Max full-workload anomaly abs error: `{p['max_full_anomaly_abs_err']:.3e}`\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify parity and benchmark faminesight.")
    parser.add_argument("--verify", action="store_true", help="Run parity, determinism, and simplex checks.")
    parser.add_argument("--regions", type=int, default=50)
    parser.add_argument("--steps", type=int, default=365)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--n-trees", type=int, default=100)
    parser.add_argument("--binary", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--markdown", type=Path, default=None)
    args = parser.parse_args()

    client = FamineSightClient(args.binary)
    parity = verify_parity(client) if args.verify else {}

    observations = generate_dataset(args.regions, args.steps, seed=1337)
    cfg = default_cfg(epochs=args.epochs, n_trees=args.n_trees)

    # Pure-Python baseline timing.
    t0 = time.perf_counter()
    py_res = run_pipeline_py(observations, cfg)
    py_elapsed_s = time.perf_counter() - t0

    # Rust release binary subprocess end-to-end timing (includes JSON stdin/stdout).
    t1 = time.perf_counter()
    rs_res = client.bench(observations, config=cfg, threads=0, include_outputs=args.verify)
    rs_sub_elapsed_s = time.perf_counter() - t1

    if args.verify:
        max_full_fc_err = 0.0
        max_full_anom_err = 0.0
        for region, py_fc in py_res["forecasts"].items():
            rs_fc = rs_res["forecasts"][region]
            assert rs_fc["alert_level"] == py_fc["alert_level"], (
                f"alert mismatch in {region}: {rs_fc['alert_level']} != {py_fc['alert_level']}"
            )
            assert abs(sum(rs_fc["ipc_probs"]) - 1.0) <= SIMPLEX_TOL
            max_full_anom_err = max(max_full_anom_err, abs(rs_fc["anomaly_score"] - py_fc["anomaly_score"]))
            max_full_fc_err = max(
                max_full_fc_err,
                *(abs(a - b) for a, b in zip(rs_fc["ipc_probs"], py_fc["ipc_probs"])),
            )
        assert max_full_anom_err <= PARITY_TOL, f"full anomaly err={max_full_anom_err}"
        assert max_full_fc_err <= PARITY_TOL, f"full forecast err={max_full_fc_err}"
        parity["max_full_anomaly_abs_err"] = max_full_anom_err
        parity["max_full_forecast_abs_err"] = max_full_fc_err

    n_obs = len(observations)
    py_ms = py_elapsed_s * 1000.0
    rs_sub_ms = rs_sub_elapsed_s * 1000.0
    rs_eng_ms = float(rs_res["elapsed_ms"])
    report = {
        "advisory_only": True,
        "verified": bool(args.verify),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "parity": parity,
        "benchmark": {
            "regions": args.regions,
            "steps_per_region": args.steps,
            "sources_per_step": SOURCE_COUNT,
            "total_observations": n_obs,
            "n_trees": args.n_trees,
            "sample_size": cfg["anomaly"]["sample_size"],
            "epochs": args.epochs,
            "lag_window": cfg["forecast"]["lag_window"],
            "python_wall_ms": round(py_ms, 3),
            "python_throughput_obs_per_sec": round(n_obs / py_elapsed_s, 1),
            "rust_subprocess_wall_ms": round(rs_sub_ms, 3),
            "rust_subprocess_throughput_obs_per_sec": round(n_obs / rs_sub_elapsed_s, 1),
            "rust_engine_ms": round(rs_eng_ms, 3),
            "rust_engine_throughput_obs_per_sec": round(float(rs_res["throughput_obs_per_sec"]), 1),
            "speedup_subprocess_vs_python": round(py_ms / rs_sub_ms, 2) if rs_sub_ms > 0 else 0.0,
            "speedup_engine_vs_python": round(py_ms / rs_eng_ms, 2) if rs_eng_ms > 0 else 0.0,
        },
    }

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(report), encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
