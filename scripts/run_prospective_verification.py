#!/usr/bin/env python3
"""Prospective zero-leakage verification protocol across five unseen simulated worlds."""

from __future__ import annotations

import itertools
import json
import math
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "scripts"))
from sim_common import (  # noqa: E402
    NODES, EDGES, HORIZON_STEPS, OPEN_SLOTS, N_DAYS, SEEDS,
    time_pattern, _metrics, cluster_ci95, cvar,
)

UNSEEN_WORLD_SEEDS = [101, 107, 113, 127, 131]
PEAK_TARGET_SLOTS = [12, 18, 24, 30, 36, 42]
SEEN_SHOCK_SETS = [("A05", "A07", "A08"), ("A02", "A05", "A07"), ("A07", "A08", "A11")]
UNSEEN_SHOCK_SETS = [("A02", "A07", "A12"), ("A05", "A08", "A11"), ("A02", "A05", "A12")]
ALL_SHOCK_SETS = SEEN_SHOCK_SETS + UNSEEN_SHOCK_SETS
SHOCK_SCALES = [0.5, 1.0, 1.35]

FULL_WEIGHTS = {"distance": 0.35, "congestion": 0.40, "priority": 0.15, "capacity": 0.10}
DISTANCE_WEIGHTS = {"distance": 1.00, "congestion": 0.00, "priority": 0.00, "capacity": 0.00}
BASE_FEATURES = ["lag0", "lag1", "lag2", "lag3", "rolling_mean", "capacity", "priority", "slot_sin", "slot_cos", "weekend"]
GRAPH_FEATURES = BASE_FEATURES + ["neighbor_lag0", "neighbor_lag1"]


def build_nodes_and_edges(deduplicate_edges: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    nodes = pd.DataFrame(NODES, columns=["node_id", "name", "node_type", "capacity", "x", "y", "priority"])
    nidx = nodes.set_index("node_id")
    seen_pairs = set()
    rows = []
    for u, v in EDGES:
        pair = tuple(sorted([u, v]))
        if deduplicate_edges and pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        ux, uy = nidx.loc[u, ["x", "y"]]
        vx, vy = nidx.loc[v, ["x", "y"]]
        dist = float(math.hypot(ux - vx, uy - vy) * 145 + 70)
        rows.append({"source": u, "target": v, "distance_m": round(dist, 1), "walk_time_min": round(dist / 75.0, 2)})
    return nodes, pd.DataFrame(rows)


def build_adj_and_neighbors(edges: pd.DataFrame) -> tuple[dict[str, list[tuple[str, float]]], dict[str, list[str]]]:
    adj: dict[str, list[tuple[str, float]]] = defaultdict(list)
    neigh: dict[str, list[str]] = defaultdict(list)
    for r in edges.itertuples(index=False):
        adj[r.source].append((r.target, float(r.distance_m)))
        adj[r.target].append((r.source, float(r.distance_m)))
        neigh[r.source].append(r.target)
        neigh[r.target].append(r.source)
    return dict(adj), dict(neigh)


def dijkstra(adj: dict[str, list[tuple[str, float]]], start: str, end: str) -> tuple[float, list[str]]:
    unvisited = set(adj)
    dist = {node: float("inf") for node in adj}
    prev = {node: None for node in adj}
    dist[start] = 0.0
    while unvisited:
        cur = min(unvisited, key=lambda n: dist[n])
        if cur == end or dist[cur] == float("inf"):
            break
        unvisited.remove(cur)
        for nb, w in adj[cur]:
            cand = dist[cur] + w
            if cand < dist[nb]:
                dist[nb] = cand
                prev[nb] = cur
    path = []
    cur = end
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    return dist[end], list(reversed(path))


def build_candidate_features(nodes: pd.DataFrame, adj: dict[str, list[tuple[str, float]]]) -> list[dict]:
    nmap = nodes.set_index("node_id")[["capacity", "priority"]].to_dict("index")
    candidates = ("A02", "A05", "A07", "A08", "A11", "A12")
    features = []
    for order_tuple in itertools.permutations(candidates, 4):
        stops = ["E0"] + list(order_tuple) + ["E1"]
        total_dist = 0.0
        full_path: list[str] = []
        for a, b in zip(stops[:-1], stops[1:]):
            d, p = dijkstra(adj, a, b)
            total_dist += d
            full_path.extend(p if not full_path else p[1:])
        attractions = [n for n in full_path if n.startswith("A")]
        counts = defaultdict(float)
        for n in attractions:
            counts[n] += 1.0
        norm = max(sum(counts.values()), 1.0)
        exp_w = {n: v / norm for n, v in counts.items()}
        prio_pen = float(np.mean([(5 - nmap[n]["priority"]) / 4.0 for n in order_tuple]))
        features.append(
            {
                "order": ">".join(order_tuple),
                "path": ">".join(full_path),
                "attractions": attractions,
                "n_attr_visits": len(attractions),
                "exposure_weights": exp_w,
                "distance_m": float(total_dist),
                "norm_distance": float(total_dist) / 3600.0,
                "priority_penalty": prio_pen,
            }
        )
    return features


def generate_world_flow(world_seed: int, nodes: pd.DataFrame, neigh: dict[str, list[str]]) -> pd.DataFrame:
    rng = np.random.default_rng(world_seed)
    capacities = nodes.set_index("node_id")["capacity"].to_dict()
    priorities = nodes.set_index("node_id")["priority"].to_dict()
    attractions = [n for n in nodes.node_id if n.startswith("A")]
    all_nodes = nodes.node_id.tolist()
    records = []
    prev = {n: (capacities[n] if capacities[n] > 0 else 420) * 0.08 for n in all_nodes}
    for day in range(N_DAYS):
        weekend = int(day % 7 in [5, 6])
        holiday_mult = 1.35 if day in [8, 9, 20, 21] else 1.0
        weather = rng.normal(1.0, 0.06)
        event_node = str(rng.choice(attractions))
        event_start = int(rng.integers(22, 38))
        for slot in range(OPEN_SLOTS):
            base = time_pattern(slot) * (1.18 if weekend else 1.0) * holiday_mult * weather
            current = {}
            for node in all_nodes:
                if node.startswith("E"):
                    cap = 420
                    popularity = 1.8 if node == "E0" else 1.25
                else:
                    cap = capacities[node]
                    popularity = 0.62 + 0.13 * priorities[node]
                incoming = float(np.mean([prev.get(nb, 0.0) for nb in neigh.get(node, [])]))
                disturbance = 1.45 if (node == event_node and event_start <= slot <= event_start + 7) else 1.0
                noise = rng.normal(0.0, cap * 0.025)
                val = 0.55 * prev[node] + 0.18 * incoming + cap * base * popularity * 0.20 * disturbance + noise
                if node == "E1":
                    val += cap * max(0.0, (slot - 42) / 18.0) * 0.28
                current[node] = float(np.clip(val, 0.0, cap * 1.28 if not node.startswith("E") else 520.0))
                rho = current[node] / cap if node.startswith("A") else 0.0
                records.append(
                    {
                        "day": day, "slot": slot, "node_id": node,
                        "visitors": round(current[node], 3), "capacity": int(cap),
                        "congestion_ratio": round(rho, 4), "weekend": weekend,
                    }
                )
            prev = current
    return pd.DataFrame(records)


def build_design_matrix(flow: pd.DataFrame, nodes: pd.DataFrame, neigh: dict[str, list[str]]) -> pd.DataFrame:
    caps = nodes.set_index("node_id")["capacity"].replace(0, 420).to_dict()
    prios = nodes.set_index("node_id")["priority"].to_dict()
    pivot = flow.pivot_table(index=["day", "slot"], columns="node_id", values="visitors").sort_index()
    rows = []
    for day, slot in pivot.index:
        target_key = (day, slot + HORIZON_STEPS)
        if target_key not in pivot.index or slot < 3:
            continue
        for node in pivot.columns:
            lag0 = pivot.loc[(day, slot), node]
            lag1 = pivot.loc[(day, slot - 1), node]
            lag2 = pivot.loc[(day, slot - 2), node]
            lag3 = pivot.loc[(day, slot - 3), node]
            nbs = [n for n in neigh.get(node, []) if n in pivot.columns]
            n0 = float(np.mean([pivot.loc[(day, slot), nb] for nb in nbs])) if nbs else lag0
            n1 = float(np.mean([pivot.loc[(day, slot - 1), nb] for nb in nbs])) if nbs else lag1
            rows.append(
                {
                    "day": int(day), "slot": int(slot), "target_slot": int(slot + HORIZON_STEPS),
                    "node_id": node, "target": float(pivot.loc[target_key, node]),
                    "lag0": float(lag0), "lag1": float(lag1), "lag2": float(lag2), "lag3": float(lag3),
                    "rolling_mean": float(np.mean([lag0, lag1, lag2, lag3])),
                    "neighbor_lag0": n0, "neighbor_lag1": n1,
                    "capacity": float(caps.get(node, 420)), "priority": float(prios.get(node, 5)),
                    "slot_sin": math.sin(2 * math.pi * slot / OPEN_SLOTS),
                    "slot_cos": math.cos(2 * math.pi * slot / OPEN_SLOTS),
                    "weekend": int(day % 7 in [5, 6]),
                }
            )
    return pd.DataFrame(rows)


def fit_world_predictors(dm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = dm[dm["day"] < 21]
    val = dm[(dm["day"] >= 21) & (dm["day"] < 25)]
    test = dm[dm["day"] >= 25]
    val_preds, test_preds, metric_rows = [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed in SEEDS:
            ghgb = HistGradientBoostingRegressor(
                max_iter=110, max_leaf_nodes=28, learning_rate=0.07, l2_regularization=0.02, random_state=seed + 80
            )
            ghgb.fit(train[GRAPH_FEATURES], train["target"])
            pv = np.clip(ghgb.predict(val[GRAPH_FEATURES]), 0.0, None)
            pt = np.clip(ghgb.predict(test[GRAPH_FEATURES]), 0.0, None)
            tv = val[["day", "slot", "target_slot", "node_id", "target", "capacity"]].copy()
            tv["prediction"] = pv
            tv["seed"] = seed
            val_preds.append(tv)
            tt = test[["day", "slot", "target_slot", "node_id", "target", "capacity"]].copy()
            tt["prediction"] = pt
            tt["seed"] = seed
            test_preds.append(tt)
            met_g = _metrics(test["target"].to_numpy(), pt, test["capacity"].to_numpy())
            met_g.update({"seed": seed, "model": "graph_hgb"})
            metric_rows.append(met_g)
            thgb = HistGradientBoostingRegressor(
                max_iter=90, max_leaf_nodes=24, learning_rate=0.08, l2_regularization=0.02, random_state=seed + 70
            )
            thgb.fit(train[BASE_FEATURES], train["target"])
            ptt = np.clip(thgb.predict(test[BASE_FEATURES]), 0.0, None)
            met_t = _metrics(test["target"].to_numpy(), ptt, test["capacity"].to_numpy())
            met_t.update({"seed": seed, "model": "temporal_hgb"})
            metric_rows.append(met_t)
    return pd.concat(val_preds, ignore_index=True), pd.concat(test_preds, ignore_index=True), pd.DataFrame(metric_rows)


def compute_node_sigma(pred_df: pd.DataFrame, attraction_ids: list[str], seed: int | None = None) -> dict[str, float]:
    sub = pred_df[pred_df["node_id"].astype(str).str.startswith("A")].copy()
    if seed is not None:
        sub = sub[sub["seed"] == seed]
    sub["abs_res_ratio"] = (sub["target"] - sub["prediction"]).abs() / sub["capacity"].clip(lower=1.0)
    by_node = sub.groupby("node_id")["abs_res_ratio"].median().to_dict()
    fallback = float(sub["abs_res_ratio"].median())
    return {n: float(max(by_node.get(n, fallback), 1e-4)) for n in attraction_ids}


def build_laplacian_solver(attraction_ids: list[str], edges: pd.DataFrame, alpha: float = 0.30) -> np.ndarray:
    idx = {n: i for i, n in enumerate(attraction_ids)}
    adj = np.zeros((len(attraction_ids), len(attraction_ids)), dtype=float)
    for r in edges.itertuples(index=False):
        if r.source in idx and r.target in idx:
            adj[idx[r.source], idx[r.target]] = 1.0
            adj[idx[r.target], idx[r.source]] = 1.0
    lap = np.diag(adj.sum(axis=1)) - adj
    return np.linalg.inv(np.eye(len(attraction_ids)) + alpha * lap)


def smooth_sigma(sigma: dict[str, float], attraction_ids: list[str], inv_mat: np.ndarray) -> dict[str, float]:
    vec = np.array([sigma[n] for n in attraction_ids], dtype=float)
    sm = np.maximum(inv_mat @ vec, 1e-4)
    return {n: float(sm[i]) for i, n in enumerate(attraction_ids)}


def score_actual(feat: dict, actual: dict[str, float]) -> dict:
    vals = [actual.get(n, 0.0) for n in feat["attractions"]]
    exp = float(np.mean(vals)) if vals else 0.0
    cap = float(np.mean([max(0.0, v - 0.8) for v in vals])) if vals else 0.0
    ovl = int(sum(v >= 0.8 for v in vals))
    cost = (
        FULL_WEIGHTS["distance"] * feat["norm_distance"]
        + FULL_WEIGHTS["congestion"] * exp
        + FULL_WEIGHTS["priority"] * feat["priority_penalty"]
        + FULL_WEIGHTS["capacity"] * cap
    )
    return {
        "route_cost": float(cost), "congestion_exposure": exp, "capacity_penalty": cap,
        "overload_count": ovl, "distance_m": feat["distance_m"], "n_attr_visits": feat["n_attr_visits"],
        "order": feat["order"], "path": feat["path"],
    }


def select_best(features: list[dict], plan_cong: dict[str, float], sigma: dict[str, float] | None, beta: float, weights: dict[str, float]) -> dict:
    best_f = None
    best_s = float("inf")
    for f in features:
        vals = [plan_cong.get(n, 0.0) for n in f["attractions"]]
        exp = float(np.mean(vals)) if vals else 0.0
        cap = float(np.mean([max(0.0, v - 0.8) for v in vals])) if vals else 0.0
        rad = 0.0
        if beta > 0.0 and sigma is not None:
            rad = math.sqrt(sum((w * sigma.get(n, 0.0)) ** 2 for n, w in f["exposure_weights"].items()))
        s = (
            weights["distance"] * f["norm_distance"]
            + weights["congestion"] * exp
            + weights["priority"] * f["priority_penalty"]
            + weights["capacity"] * cap
            + beta * rad
        )
        if s < best_s:
            best_s = s
            best_f = f
    return best_f  # type: ignore[return-value]


def evaluate_policies_on_scenario(features, actual, current, predicted, base_sigma, attraction_ids, inv_lap, meta) -> list[dict]:
    dyn_sigma = {n: float(base_sigma[n] + 0.50 * abs(predicted.get(n, 0.0) - current.get(n, 0.0))) for n in attraction_ids}
    dyn_smooth = smooth_sigma(dyn_sigma, attraction_ids, inv_lap)
    ora_f = select_best(features, actual, None, 0.0, FULL_WEIGHTS)
    ora_cost = score_actual(ora_f, actual)["route_cost"]
    specs = [
        ("shortest_distance", current, None, 0.0, DISTANCE_WEIGHTS),
        ("current_state", current, None, 0.0, FULL_WEIGHTS),
        ("det_prediction", predicted, None, 0.0, FULL_WEIGHTS),
        ("erer_dyn_b0.40", predicted, dyn_sigma, 0.40, FULL_WEIGHTS),
        ("erer_dyn_b0.80", predicted, dyn_sigma, 0.80, FULL_WEIGHTS),
        ("erer_dyn_b1.20", predicted, dyn_sigma, 1.20, FULL_WEIGHTS),
        ("erer_smooth_b0.80", predicted, dyn_smooth, 0.80, FULL_WEIGHTS),
        ("oracle_actual", actual, None, 0.0, FULL_WEIGHTS),
    ]
    out = []
    for mname, pcong, sig, beta, w in specs:
        chosen = select_best(features, pcong, sig, beta, w)
        sc = score_actual(chosen, actual)
        sc["oracle_regret"] = sc["route_cost"] - ora_cost
        sc["method"] = mname
        sc.update(meta)
        out.append(sc)
    return out


def run_world(world_seed: int, deduplicate_edges: bool = True):
    nodes, edges = build_nodes_and_edges(deduplicate_edges=deduplicate_edges)
    adj, neigh = build_adj_and_neighbors(edges)
    features = build_candidate_features(nodes, adj)
    attraction_ids = sorted(n for n in nodes["node_id"] if n.startswith("A"))
    inv_lap = build_laplacian_solver(attraction_ids, edges, alpha=0.30)
    flow = generate_world_flow(world_seed, nodes, neigh)
    dm = build_design_matrix(flow, nodes, neigh)
    val_preds, test_preds, pred_metrics = fit_world_predictors(dm)
    pred_metrics["world_seed"] = world_seed
    flow_a = flow[flow["node_id"].str.startswith("A")]
    cong_map = flow_a.groupby(["day", "slot"]).apply(
        lambda g: dict(zip(g["node_id"], g["congestion_ratio"])), include_groups=False
    ).to_dict()
    val_sigmas = {s: compute_node_sigma(val_preds, attraction_ids, seed=s) for s in SEEDS}
    clean_rows, stress_rows = [], []
    for seed in SEEDS:
        sub_p = test_preds[(test_preds["seed"] == seed) & (test_preds["node_id"].str.startswith("A"))]
        pred_map = {
            (int(d), int(ts)): {r.node_id: float(r.prediction / max(r.capacity, 1.0)) for r in grp.itertuples(index=False)}
            for (d, ts), grp in sub_p.groupby(["day", "target_slot"])
        }
        for day in range(25, 30):
            for tslot in range(6, 57):
                rk = f"w{world_seed}_s{seed}_d{day}_t{tslot}"
                clean_rows.extend(
                    evaluate_policies_on_scenario(
                        features, cong_map[(day, tslot)], cong_map[(day, tslot - HORIZON_STEPS)],
                        pred_map[(day, tslot)], val_sigmas[seed], attraction_ids, inv_lap,
                        {"run_key": rk, "world_seed": world_seed, "seed": seed, "day": day, "slot": tslot},
                    )
                )
        w_idx = UNSEEN_WORLD_SEEDS.index(world_seed) if world_seed in UNSEEN_WORLD_SEEDS else 0
        for d_idx, day in enumerate(range(25, 30)):
            for s_idx, tslot in enumerate(PEAK_TARGET_SLOTS):
                c_idx = (s_idx + d_idx + w_idx) % len(ALL_SHOCK_SETS)
                shock_nodes = ALL_SHOCK_SETS[c_idx]
                scale = SHOCK_SCALES[(d_idx + s_idx + 2 * w_idx) % len(SHOCK_SCALES)]
                shock_mag = scale * (0.22 + 0.04 * ((day + tslot) % 3))
                actual = dict(cong_map[(day, tslot)])
                predicted = dict(pred_map[(day, tslot)])
                current = dict(cong_map[(day, tslot - HORIZON_STEPS)])
                for n in shock_nodes:
                    actual[n] = min(1.35, actual[n] + shock_mag)
                    predicted[n] = min(1.35, predicted[n] + 0.45 * shock_mag)
                    current[n] = min(1.35, current[n] + 0.10 * shock_mag)
                rk = f"w{world_seed}_s{seed}_d{day}_t{tslot}"
                stress_rows.extend(
                    evaluate_policies_on_scenario(
                        features, actual, current, predicted, val_sigmas[seed], attraction_ids, inv_lap,
                        {
                            "run_key": rk, "world_seed": world_seed, "seed": seed, "day": day, "slot": tslot,
                            "shock_nodes": ",".join(shock_nodes),
                            "topology_group": "unseen" if shock_nodes in UNSEEN_SHOCK_SETS else "seen",
                            "shock_scale": scale,
                        },
                    )
                )
    return pd.DataFrame(clean_rows), pd.DataFrame(stress_rows), pred_metrics


def main() -> None:
    clean_all, stress_all, pred_all = [], [], []
    for ws in UNSEEN_WORLD_SEEDS:
        c_df, s_df, p_df = run_world(ws, deduplicate_edges=True)
        clean_all.append(c_df)
        stress_all.append(s_df)
        pred_all.append(p_df)
    pd.concat(clean_all, ignore_index=True).to_csv(OUT_DIR / "prospective_clean_metrics.csv", index=False)
    pd.concat(stress_all, ignore_index=True).to_csv(OUT_DIR / "prospective_stress_metrics.csv", index=False)
    pd.concat(pred_all, ignore_index=True).to_csv(OUT_DIR / "prospective_forecast_metrics.csv", index=False)
    print("Saved prospective verification outputs to", OUT_DIR)


if __name__ == "__main__":
    main()
