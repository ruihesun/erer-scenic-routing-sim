#!/usr/bin/env python3
"""R=40 CRN comparator check applying Top-3 splitting to Det. prediction and Current-state."""
from __future__ import annotations
import json, math, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results"
sys.path.insert(0, str(ROOT / "scripts"))
import run_m3_revision_experiments as m3


def sim_top3(args):
    seed, d_mult, surge, weekend, base_pol, model, s_val = args
    streams = m3.generate_streams_ext(seed, d_mult, surge)
    n_arr_per_min = streams["n_arr_per_min"]
    u_comp, u_split, unguided_routes, dwell_mult, exog = (
        streams["u_comp"], streams["u_split"], streams["unguided_routes"], streams["dwell_mult"], streams["exog"]
    )
    active = []
    node_agents = np.zeros(m3.N_NODES, dtype=float)
    slot_history = []
    top3 = np.array([int(np.argmin(m3.NORM_DIST))] * 3, dtype=int)
    arr_ptr = 0
    total_ovl = 0.0
    total_wait = 0.0
    total_prio = 0.0
    peak_rho = 0.0
    for m in range(600):
        occ = node_agents + exog[m]
        rho_live = np.where(m3.IS_ATTR, occ / m3.CAPS, 0.0)
        if m % 10 == 0:
            slot = m // 10
            slot_history.append(occ.copy())
            mu_pred = rho_live if base_pol == "Current-state" else m3.predict_30min_from_history(model, slot_history, slot, weekend)
            sc = m3.score_all_routes(base_pol, rho_live, rho_live, mu_pred, s_val)
            top3 = np.argsort(sc)[:3]
        if 60 <= m < 570:
            pr = float(rho_live[m3.IS_ATTR].max())
            if pr > peak_rho:
                peak_rho = pr
        for _ in range(int(n_arr_per_min[m])):
            ridx = int(top3[u_split[arr_ptr]]) if u_comp[arr_ptr] < 0.60 else int(unguided_routes[arr_ptr])
            dm = float(dwell_mult[arr_ptr])
            arr_ptr += 1
            total_prio += m3.PRIO_UTIL[ridx]
            active.append([ridx, 0, 0, m3.ROUTE_WALK_MINS[ridx][0], dm, m, 0.0])
        nxt = []
        for ag in active:
            ridx, st, ph, rem, dm, am, wa = ag
            if ph == 1:
                cn = m3.ROUTE_PATHS_IDX[ridx][st]
                if m3.IS_ATTR[cn] and rho_live[cn] >= 0.80:
                    total_ovl += 1.0
            rem -= 1
            if rem > 0:
                ag[3] = rem
                nxt.append(ag)
                continue
            path = m3.ROUTE_PATHS_IDX[ridx]
            if ph == 0:
                ns = st + 1
                dn = path[ns]
                if ns == len(path) - 1:
                    total_wait += wa
                    continue
                node_agents[dn] += 1.0
                rn = (node_agents[dn] + exog[m, dn]) / m3.CAPS[dn]
                ex_v = max(0.0, rn - 0.80)
                if dn in m3.ROUTE_CHOSEN_SET[ridx]:
                    bd, wd = 12.0 * dm, min(25.0, 22.0 * ex_v * ex_v)
                else:
                    bd, wd = 3.0 * dm, min(8.0, 6.0 * ex_v * ex_v)
                ag[1], ag[2], ag[3], ag[6] = ns, 1, max(1, int(round(bd + wd))), wa + wd
                nxt.append(ag)
            else:
                node_agents[path[st]] -= 1.0
                ag[2], ag[3] = 0, m3.ROUTE_WALK_MINS[ridx][st]
                nxt.append(ag)
        active = nxt
    for ag in active:
        total_wait += ag[6]
    n_tot = max(streams["total_arr"], 1)
    return {"ovl": total_ovl, "wait": total_wait / n_tot, "peak_rho": peak_rho, "prio_util": total_prio / n_tot}


def main():
    t0 = time.time()
    mdl, sv, _ = m3.train_closed_loop_forecaster(base_seed=2026)
    regimes = {
        "Peak": (1, 1.25, None),
        "Upper-surge": (2, 1.18, {"nodes": ["A05", "A07", "A08"], "windows": [(100, 90, 0.45), (240, 90, 0.45), (380, 80, 0.40)], "mode": "frac"}),
    }
    df_a1 = pd.read_csv(OUT_DIR / "m3_a1_main_r40.csv")
    out = {}
    for r_name, (r_idx, dm, sg) in regimes.items():
        out[r_name] = {}
        j_top3 = df_a1[(df_a1["regime"] == r_name) & (df_a1["policy"] == "ERER-Joint (Top-3 split)")].sort_values("rep")["overload_visitor_min"].to_numpy()
        for bp in ["Det. prediction", "Current-state"]:
            jobs = [(50000 + r_idx * 1000 + rep * 17, dm, sg, int(rep % 7 in (5, 6)), bp, mdl, sv) for rep in range(40)]
            with ProcessPoolExecutor(max_workers=8) as ex:
                res = list(ex.map(sim_top3, jobs))
            ov = np.array([x["ovl"] for x in res])
            wt = np.array([x["wait"] for x in res])
            pr = np.array([x["peak_rho"] for x in res])
            pu = np.array([x["prio_util"] for x in res])
            tc = float(stats.t.ppf(0.975, df=39))
            diff = ov - j_top3
            out[r_name][f"{bp} Top-3"] = {
                "ovl_k_mean": round(float(ov.mean()/1e3), 2),
                "ovl_k_ci95": round(float(tc * ov.std(ddof=1) / math.sqrt(40) / 1e3), 2),
                "wait_mean": round(float(wt.mean()), 2),
                "peak_rho_mean": round(float(pr.mean()), 3),
                "prio_util_mean": round(float(pu.mean()), 3),
                "paired_erer_top3_vs_this_k": round(float(diff.mean()/1e3), 2),
                "paired_ci95_k": round(float(tc * diff.std(ddof=1) / math.sqrt(40) / 1e3), 2),
            }
    (OUT_DIR / "m3_top3_comparator_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
