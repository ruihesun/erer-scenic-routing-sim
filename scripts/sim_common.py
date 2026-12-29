"""Self-contained network constants and statistical helpers for ERER simulation."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error


def congestion_class(rho: float) -> str:
    if rho < 0.5:
        return "low"
    if rho < 0.8:
        return "medium"
    return "high"


HORIZON_STEPS = 3
INTERVAL_MINUTES = 10
OPEN_SLOTS = 60
N_DAYS = 30
SEEDS = [7, 11, 19]
NODES = [
    ('E0', 'Entrance West', 'entrance', 0, 0.0, 0.0, 5),
    ('E1', 'Entrance East', 'entrance', 0, 10.0, 0.3, 5),
    ('A01', 'Lake View', 'attraction', 260, 1.2, 2.1, 5),
    ('A02', 'Flower Valley', 'attraction', 230, 2.5, 3.6, 4),
    ('A03', 'Museum', 'attraction', 180, 3.6, 1.2, 4),
    ('A04', 'Forest Walk', 'attraction', 220, 4.7, 4.2, 3),
    ('A05', 'Waterfall', 'attraction', 190, 5.7, 2.6, 5),
    ('A06', 'Tea Garden', 'attraction', 170, 6.7, 4.6, 3),
    ('A07', 'Viewing Tower', 'attraction', 160, 7.4, 2.0, 5),
    ('A08', 'Children Park', 'attraction', 210, 8.3, 3.8, 4),
    ('A09', 'Wetland', 'attraction', 180, 2.1, -1.0, 3),
    ('A10', 'Old Street', 'attraction', 240, 4.3, -1.5, 4),
    ('A11', 'Temple', 'attraction', 200, 6.4, -1.1, 5),
    ('A12', 'Food Court', 'attraction', 280, 8.2, -0.8, 4),
]
EDGES = [
    ('E0', 'A01'), ('E0', 'A09'), ('A01', 'A02'), ('A01', 'A03'), ('A02', 'A04'),
    ('A02', 'A03'), ('A03', 'A05'), ('A03', 'A10'), ('A04', 'A05'), ('A04', 'A06'),
    ('A05', 'A06'), ('A05', 'A07'), ('A06', 'A08'), ('A07', 'A08'), ('A07', 'A11'),
    ('A08', 'E1'), ('A09', 'A10'), ('A10', 'A11'), ('A11', 'A12'), ('A12', 'E1'),
    ('A09', 'A03'), ('A10', 'A05'), ('A11', 'A07'), ('A12', 'A08'), ('A04', 'A07'),
    ('A06', 'A12'),
]


def time_pattern(slot: int) -> float:
    hour = 8.0 + slot * INTERVAL_MINUTES / 60.0
    morning = math.exp(-((hour - 10.2) ** 2) / 3.0)
    noon = 0.8 * math.exp(-((hour - 12.8) ** 2) / 2.4)
    afternoon = 0.9 * math.exp(-((hour - 15.4) ** 2) / 3.8)
    closing = 0.35 * math.exp(-((hour - 17.3) ** 2) / 1.2)
    return 0.18 + morning + noon + afternoon + closing


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, capacity: np.ndarray) -> dict[str, float]:
    y_pred = np.clip(y_pred, 0, None)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 10.0))) * 100.0)
    true_cls = [congestion_class(y / c) for y, c in zip(y_true, capacity)]
    pred_cls = [congestion_class(y / c) for y, c in zip(y_pred, capacity)]
    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "MAPE": round(mape, 4),
        "accuracy": round(accuracy_score(true_cls, pred_cls), 4),
        "macro_f1": round(f1_score(true_cls, pred_cls, average="macro"), 4),
    }


def cvar(values: pd.Series, q: float = 0.95) -> float:
    thr = values.quantile(q)
    tail = values[values >= thr]
    return float(tail.mean()) if len(tail) else float(values.mean())


def naive_ci95(series: pd.Series) -> dict:
    n = int(len(series))
    m = float(series.mean())
    sd = float(series.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    return {
        "mean": m,
        "std": sd,
        "n": n,
        "se": se,
        "ci95_half_z": 1.96 * se,
        "ci95_lo_z": m - 1.96 * se,
        "ci95_hi_z": m + 1.96 * se,
    }


def cluster_ci95(df: pd.DataFrame, val_col: str, cluster_cols: list[str]) -> dict:
    """Cluster-robust mean and 95% CI using cluster totals/means (t-dist with G-1 df)."""
    g = df.groupby(cluster_cols, observed=True)[val_col].agg(["mean", "count", "sum"]).reset_index()
    n_clusters = len(g)
    n_obs = len(df)
    mean_val = float(df[val_col].mean())
    if n_clusters <= 1:
        return {
            "mean": mean_val, "n_obs": n_obs, "n_clusters": n_clusters,
            "se": float("nan"), "ci95_half_t": float("nan"), "ci95_half_z": float("nan"),
        }
    deviations = df[val_col] - mean_val
    cluster_dev_sums = deviations.groupby([df[c] for c in cluster_cols]).sum()
    var = (n_clusters / (n_clusters - 1)) * float((cluster_dev_sums ** 2).sum()) / (n_obs ** 2)
    se = math.sqrt(max(var, 0.0))
    t_crit = float(stats.t.ppf(0.975, df=n_clusters - 1))
    return {
        "mean": mean_val,
        "n_obs": int(n_obs),
        "n_clusters": int(n_clusters),
        "se": se,
        "ci95_half_t": t_crit * se,
        "ci95_half_z": 1.96 * se,
        "ci95_lo_t": mean_val - t_crit * se,
        "ci95_hi_t": mean_val + t_crit * se,
        "p_val_t": float(2 * (1 - stats.t.cdf(abs(mean_val) / se, df=n_clusters - 1))) if se > 0 else float("nan"),
    }
