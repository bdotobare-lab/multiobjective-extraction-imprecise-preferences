"""Ternary preference-operation map, preference acceptability under imprecise weights (SMAA on
the weights only) and sensitivity to the desirability limits (Sections 2.4-2.5; Tables S4, S8)."""
import math
from collections import Counter

import numpy as np
import pandas as pd

import settings as S
import core as C
import robustness

TERNARY_VERTICES = {"YR": np.array([1.0, 0.0]), "WAC": np.array([0.5, np.sqrt(3.0) / 2.0]),
                    "SOL": np.array([0.0, 0.0])}


def barycentric(P):
    """(n x 3) weights or profiles in the order YR, WAC, SOL -> plane coordinates."""
    P = np.atleast_2d(np.asarray(P, dtype=float))
    P = P / P.sum(axis=1, keepdims=True)
    return P @ np.vstack([TERNARY_VERTICES[k] for k in ("YR", "WAC", "SOL")])


def preference_map(models, fronts):
    """S11: recommended front solution at every node of the weight simplex (step 1/30)."""
    W = C.simplex_grid(S.SIMPLEX_STEP)
    out = {}
    for tech in S.TECHNOLOGIES:
        rows, X = [], []
        for w in W:
            sel = C.select_on_front(fronts[tech], models, w)
            X.append(sel["x"])
            row = {"Technology": tech, "w_YR": w[0], "w_WAC": w[1], "w_SOL": w[2],
                   "Front solution index": sel["index"] + 1, "D (within technology)": sel["D"]}
            for j, x in enumerate(S.factors(tech)):
                row[f"{x} (coded)"] = float(sel["x"][j])
                row[S.factor_column(tech, x)] = float(sel["real"][j])
            for j, r in enumerate(S.RESPONSES):
                row[S.response_column(r)] = float(sel["Y"][j] * S.PRESENTATION_FACTOR[r])
                row[f"d({r})"] = float(sel["d"][j])
            rows.append(row)
        out[tech] = {"W": W, "X": np.array(X), "table": pd.DataFrame(rows)}
    return out


def scenarios_vs_map(models, fronts, pmap, tolerance=0.05, tol_D=1e-9):
    """S13: each declared scenario against the map (identity on a node, containment otherwise,
    and cross-optimality with the neighbouring nodes)."""
    rows = []
    for tech in S.TECHNOLOGIES:
        W, table, X_map = pmap[tech]["W"], pmap[tech]["table"], pmap[tech]["X"]
        P_nodes = barycentric(W)
        widths = C.domain_widths(tech)
        for label, weights in S.SCENARIOS.items():
            w = np.array(weights, dtype=float)
            w = w / w.sum()
            sel = C.select_on_front(fronts[tech], models, w)
            d = np.sqrt(((P_nodes - barycentric(w.reshape(1, -1))[0]) ** 2).sum(axis=1))
            near = np.argsort(d)[:3]
            on_node = bool(d[near[0]] < 1e-9)
            D_neigh = C.desirability_at(models, tech, X_map[near], w)[2]
            scenario_optimal = bool(sel["D"] + tol_D >= float(D_neigh.max()))
            nodes_optimal = True
            for i in near:
                D_pair = C.desirability_at(models, tech, np.vstack([X_map[i], sel["x"]]), W[i])[2]
                nodes_optimal &= bool(D_pair[0] + tol_D >= D_pair[1])
            row = {"Technology": tech, "Scenario (YR:WAC:SOL)": label,
                   "Falls exactly on a mesh node": on_node,
                   "Distance to nearest node (simplex units)": float(d[near[0]]),
                   "Map front solution (nearest node)": int(table["Front solution index"].iloc[near[0]]),
                   "Scenario front solution": int(sel["index"] + 1),
                   "D of scenario choice at scenario weights": float(sel["D"]),
                   "Best D among neighbouring choices at scenario weights": float(D_neigh.max()),
                   "Scenario choice optimal against neighbours": scenario_optimal,
                   "Neighbour choices optimal at their own weights": nodes_optimal}
            deviations = []
            for j, x in enumerate(S.factors(tech)):
                col = S.factor_column(tech, x)
                v = float(sel["real"][j])
                nodes = table[col].iloc[near].to_numpy(float)
                row[f"{col} scenario"] = v
                row[f"{col} map (nearest node)"] = float(nodes[0])
                delta = (abs(nodes[0] - v) if on_node
                         else max(0.0, v - nodes.max(), nodes.min() - v))
                row[f"{col} deviation"] = delta
                deviations.append(delta / widths[j])
            row["Max deviation (fraction of domain width)"] = float(max(deviations))
            row["Tolerance (fraction of domain width)"] = tolerance
            if on_node:
                contained = bool(row["Scenario front solution"] == row["Map front solution (nearest node)"]
                                 and max(deviations) < 1e-9)
            else:
                contained = bool(max(deviations) <= tolerance)
            row["Containment check"] = contained
            row["Scenario consistent with continuous map"] = bool(
                contained and scenario_optimal and nodes_optimal)
            rows.append(row)
    return pd.DataFrame(rows)


def smaa(fronts):
    """S26 (acceptability of each operational cell), T15 (summary) and S27 (convergence)."""
    acc_rows, summary_rows, conv_rows, main_winners = [], [], [], {}
    for tech in S.TECHNOLOGIES:
        X = np.asarray(fronts[tech]["X"], dtype=float)
        Y = np.asarray(fronts[tech]["Y"], dtype=float)
        d = C.desirability_matrix(tech, Y)
        valid = np.flatnonzero(np.all(d > 0.0, axis=1))   # all three d_i positive
        log_d = np.log(d[valid])
        keys, meta, real = C.cell_metadata(tech, X)
        ids = np.array([meta[k]["id"] for k in keys], dtype=object)
        for number, (dist, alpha) in enumerate(S.SMAA_DISTRIBUTIONS.items()):
            alpha = np.asarray(alpha, dtype=float)
            rng = np.random.default_rng(S.SMAA_SEED + 10_000 * S.TECHNOLOGIES.index(tech) + number)
            W = rng.dirichlet(alpha, size=S.N_SMAA)
            winners = C.smaa_winners(log_d, valid, W)
            win_ids = ids[winners]
            if dist == S.MAIN_SMAA_DISTRIBUTION:
                main_winners[tech] = win_ids
            rows = []
            for cell, n in Counter(win_ids.tolist()).items():
                m = meta[next(k for k, v in meta.items() if v["id"] == cell)]
                rep = Counter(winners[win_ids == cell].tolist()).most_common(1)[0][0]
                p = n / S.N_SMAA
                se = math.sqrt(p * (1.0 - p) / S.N_SMAA)
                row = {"Technology": tech, "Distribution": dist, "alpha_YR": float(alpha[0]),
                       "alpha_WAC": float(alpha[1]), "alpha_SOL": float(alpha[2]),
                       "Monte Carlo draws": int(S.N_SMAA), "Operational cell": cell,
                       "Operational intervals": m["label"], "Winning draws": int(n),
                       "Acceptability": float(p), "Acceptability (%)": float(100.0 * p),
                       "Monte Carlo SE (percentage points)": float(100.0 * se),
                       "Monte Carlo 95% half-width (percentage points)": float(100.0 * 1.96 * se),
                       "Representative Pareto solution": int(rep + 1)}
                for j, x in enumerate(S.factors(tech)):
                    name, unit = S.FACTOR_NAMES[tech][x], S.unit_suffix(tech, x)
                    row[f"{name} lower{unit}"] = float(m["intervals"][j][0])
                    row[f"{name} upper{unit}"] = float(m["intervals"][j][1])
                    row[f"Representative {name}{unit}"] = float(real[rep, j])
                for j, r in enumerate(S.RESPONSES):
                    row[f"Representative {S.response_column(r)}"] = float(
                        Y[rep, j] * S.PRESENTATION_FACTOR[r])
                rows.append(row)
            rows.sort(key=lambda f: (-f["Acceptability"], f["Operational cell"]))
            cum = 0.0
            for rank, row in enumerate(rows, 1):
                cum += row["Acceptability"]
                row["Rank within technology and distribution"] = rank
                row["Cumulative acceptability (%)"] = 100.0 * cum
                acc_rows.append(row)
            top = rows[0]
            summary_rows.append({
                "Technology": tech, "Distribution": dist, "alpha_YR": float(alpha[0]),
                "alpha_WAC": float(alpha[1]), "alpha_SOL": float(alpha[2]),
                "Monte Carlo draws": int(S.N_SMAA),
                "Most acceptable operational cell": top["Operational cell"],
                "Operational intervals": top["Operational intervals"],
                "Top-cell acceptability (%)": top["Acceptability (%)"],
                "Top-cell Monte Carlo 95% half-width (percentage points)":
                    top["Monte Carlo 95% half-width (percentage points)"],
                "Top-3 cumulative acceptability (%)": float(100.0 * sum(f["Acceptability"] for f in rows[:3])),
                "Cells with non-zero acceptability": int(len(rows)),
                "Cells with acceptability >= 1%": int(sum(f["Acceptability"] >= 0.01 for f in rows))})
        # convergence: first 5,000 and 10,000 draws of the same sequence against all 20,000
        full = main_winners[tech]
        p_full = {k: v / S.N_SMAA for k, v in Counter(full.tolist()).items()}
        top_full = max(p_full, key=p_full.get)
        for n in sorted(set(S.SMAA_CONVERGENCE_POINTS) | {S.N_SMAA}):
            p_n = {k: v / n for k, v in Counter(full[:n].tolist()).items()}
            diffs = [abs(p_n.get(k, 0.0) - p_full.get(k, 0.0)) for k in set(p_full) | set(p_n)]
            top_n = max(p_n, key=p_n.get)
            conv_rows.append({
                "Technology": tech, "Distribution": S.MAIN_SMAA_DISTRIBUTION, "Draws used": int(n),
                "Reference draws": int(S.N_SMAA), "Most acceptable operational cell": top_n,
                "Same top cell as full simulation": bool(top_n == top_full),
                "Top-cell acceptability (%)": float(100.0 * p_n[top_n]),
                "Maximum absolute probability difference (percentage points)": float(
                    100.0 * max(diffs, default=0.0)),
                "Total variation distance": float(0.5 * sum(diffs))})
    return pd.DataFrame(acc_rows), pd.DataFrame(summary_rows), pd.DataFrame(conv_rows)


def limit_sensitivity(models, fronts):
    """S30: one desirability limit changed at a time; equal-weight condition, preference map,
    most acceptable cell (uniform weights) and operating region at 10 % loss, on the same front."""
    weights = S.SCENARIOS["1:1:1"]
    W_map = C.simplex_grid(S.SIMPLEX_STEP)
    rows = []
    for tech in S.TECHNOLOGIES:
        front = fronts[tech]
        widths = np.array(C.domain_widths(tech))
        keys, meta, _ = C.cell_metadata(tech, np.asarray(front["X"], dtype=float))
        ids = np.array([meta[k]["id"] for k in keys], dtype=object)
        label_of = {m["id"]: m["label"] for m in meta.values()}
        rng = np.random.default_rng(S.SMAA_SEED + 10_000 * S.TECHNOLOGIES.index(tech))
        W_smaa = rng.dirichlet(np.ones(3), size=S.N_SMAA)

        def evaluate():
            sel = C.select_on_front(front, models, weights)
            map_idx = np.array([C.select_on_front(front, models, w)["index"] for w in W_map])
            d = C.desirability_matrix(tech, np.asarray(front["Y"], dtype=float))
            valid = np.flatnonzero(np.all(d > 0.0, axis=1))
            winners = C.smaa_winners(np.log(d[valid]), valid, W_smaa)
            cell, n = Counter(ids[winners].tolist()).most_common(1)[0]
            region = robustness.operating_region(models, tech, sel["x"], weights, float(sel["D"]))
            return sel, map_idx, cell, 100.0 * n / len(W_smaa), len(valid), region["info"]

        base = evaluate()
        cases = [("Declared limits (main analysis)", None)] + [
            (f"{r} {'upper' if k else 'lower'} limit {'+' if delta > 0 else '−'}"
             f"{abs(delta) * S.PRESENTATION_FACTOR[r]:g} {S.RESPONSE_UNITS[r]}", (r, k, delta))
            for r, k, delta in S.LIMIT_SENSITIVITY_CASES[tech]]
        for name, change in cases:
            original = {r: tuple(v) for r, v in S.DESIRABILITY_LIMITS[tech].items()}
            try:
                if change is not None:
                    r, k, delta = change
                    new = list(original[r])
                    new[k] += delta
                    S.DESIRABILITY_LIMITS[tech][r] = tuple(new)
                sel, map_idx, cell, acc, n_valid, info = base if change is None else evaluate()
                case_limits = {r: tuple(v) for r, v in S.DESIRABILITY_LIMITS[tech].items()}
            finally:
                S.DESIRABILITY_LIMITS[tech].update(original)
            real = C.coded_to_real(tech, np.asarray(sel["x"]).reshape(1, -1))[0]
            real_base = C.coded_to_real(tech, np.asarray(base[0]["x"]).reshape(1, -1))[0]
            row = {"Technology": tech, "Case": name}
            for r in S.RESPONSES:
                L, U = case_limits[r]
                f = S.PRESENTATION_FACTOR[r]
                row[f"{r} limits ({S.RESPONSE_UNITS[r]})"] = f"{L * f:g}–{U * f:g}"
            for j, x in enumerate(S.factors(tech)):
                row[f"Equal-weight {S.factor_column(tech, x)}"] = float(real[j])
            for j, r in enumerate(S.RESPONSES):
                row[f"Equal-weight {S.response_column(r)}"] = float(sel["Y"][j] * S.PRESENTATION_FACTOR[r])
            row["Equal-weight D (within case)"] = float(sel["D"])
            row["Max shift of the equal-weight condition (% of domain width)"] = float(
                100.0 * np.max(np.abs(real - real_base) / widths))
            row["Map nodes selecting a different front solution (%)"] = float(
                100.0 * np.mean(map_idx != base[1]))
            row["Most acceptable cell (uniform weights)"] = label_of[cell]
            row["Acceptability of that cell (%)"] = float(acc)
            row["Same most acceptable cell as main analysis"] = bool(cell == base[2])
            row["Front solutions competing in SMAA"] = int(n_valid)
            row["Operating region at 10 % loss (% of domain)"] = float(info["Volume share of the domain (%)"])
            rows.append(row)
    return pd.DataFrame(rows)
