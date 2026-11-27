"""Table S9: acceptability of the operational cells when the uncertainty of the model
coefficients is propagated (Section 2.5, Supplementary Note S2). Called by run_analysis.py.

Four analyses with common random numbers (20,000 draws each), selecting the maximum weighted
geometric-mean desirability on a regular grid of Omega (51^3 points for HWE, 263^2 for USAE):
  A  weights only:            w ~ Dirichlet(1,1,1), coefficients fixed at their estimates
  B  coefficients only:       w = 1:1:1, beta ~ multivariate t (n - p df)
  C  weights and coefficients: w ~ Dirichlet(1,1,1), beta ~ multivariate t        (main case)
  D  as C with beta from a joint residual bootstrap (complete runs resampled)
Multivariate t: beta* = beta_hat + L z sqrt(nu / chi2_nu), L L' = Cov(beta_hat).
Writes TableS9_cells.csv, TableS9_summary.csv and TableS9_models.csv.
"""
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import settings as S
import core as C

N_DRAWS = 20_000
SEED = 20261124
GRID = {"HWE": 51, "USAE": 263}
BLOCK = 40


class Technology:
    """Grid, operational cells and models of one technology."""

    def __init__(self, tech, models, designs):
        self.tech = tech
        self.G = np.asarray(C.regular_grid(tech, GRID[tech]), dtype=float)
        self.mods = [models[(tech, r)] for r in S.RESPONSES]
        self.Mg = [C.model_matrix(self.G, m["terms"]) for m in self.mods]
        self.L = np.array([S.DESIRABILITY_LIMITS[tech][r][0] for r in S.RESPONSES])
        self.U = np.array([S.DESIRABILITY_LIMITS[tech][r][1] for r in S.RESPONSES])
        keys, meta, self.real = C.cell_metadata(tech, self.G)
        labels = [meta[k]["label"] for k in keys]
        self.cell_names = sorted(set(labels))
        index = {e: i for i, e in enumerate(self.cell_names)}
        self.cell = np.array([index[e] for e in labels], dtype=int)
        X = designs[tech][list(S.factors(tech))].to_numpy(float)
        self.n_runs = len(X)
        self.pinv = [np.linalg.pinv(C.model_matrix(X, m["terms"])) for m in self.mods]
        self.fitted = [np.asarray(m["fitted"], float) for m in self.mods]
        self.resid = []                        # leverage-scaled, centred residuals
        for m in self.mods:
            e = np.asarray(m["resid"], float) / np.sqrt(1.0 - np.asarray(m["leverage"], float))
            self.resid.append(e - e.mean())

    def draw_t(self, rng, n):
        out = []
        for m in self.mods:
            b = np.asarray(m["beta"], float)
            Lc = np.linalg.cholesky(np.asarray(m["cov_beta"], float))
            df = int(m["df_resid"])
            factor = np.sqrt(df / rng.chisquare(df, size=n))
            z = rng.standard_normal((len(b), n))
            out.append(b[:, None] + (Lc @ z) * factor[None, :])
        return out

    def draw_bootstrap(self, rng, n):
        idx = rng.integers(0, self.n_runs, size=(self.n_runs, n))
        return [pinv @ (yhat[:, None] + e[idx]) for pinv, yhat, e in zip(self.pinv, self.fitted, self.resid)]

    def fixed(self, n):
        return [np.repeat(np.asarray(m["beta"], float)[:, None], n, axis=1) for m in self.mods]

    def winners(self, W, betas):
        """Grid point with the largest weighted log-desirability for each (w, beta) pair."""
        n = len(W)
        win, feasible = np.empty(n, dtype=int), np.empty(n, dtype=bool)
        for start in range(0, n, BLOCK):
            end = min(start + BLOCK, n)
            layers = []
            for j, (Mg, B) in enumerate(zip(self.Mg, betas)):
                d = np.clip((Mg @ B[:, start:end] - self.L[j]) / (self.U[j] - self.L[j]), 0.0, 1.0)
                with np.errstate(divide="ignore"):
                    layers.append(np.log(d))
            w = W[start:end] / W[start:end].sum(axis=1, keepdims=True)
            logD = np.einsum("rpb,br->pb", np.stack(layers), w)
            g = np.argmax(logD, axis=0)
            win[start:end] = g
            feasible[start:end] = np.isfinite(logD[g, np.arange(end - start)])
        return win, feasible


def summarise(T, name, win, feasible, ref_cells=None):
    n = len(win)
    cells = T.cell[win]
    rows = []
    for c, k in sorted(Counter(cells[feasible].tolist()).items(), key=lambda kv: -kv[1]):
        p = k / n
        rows.append({"Technology": T.tech, "Version": name, "Operational cell": T.cell_names[c],
                     "Winning draws": k, "Acceptability (%)": 100 * p,
                     "MC 95% half-width (pp)": 100 * 1.96 * math.sqrt(p * (1 - p) / n)})
    table = pd.DataFrame(rows)
    real = T.real[win[feasible]]
    summary = {"Technology": T.tech, "Version": name, "Draws": n,
               "Infeasible draws (all D = 0)": int((~feasible).sum()),
               "Most acceptable cell": rows[0]["Operational cell"],
               "Top-cell acceptability (%)": rows[0]["Acceptability (%)"],
               "Top-cell MC 95% half-width (pp)": rows[0]["MC 95% half-width (pp)"],
               "Top-3 cumulative (%)": float(table["Acceptability (%)"].head(3).sum()),
               "Cells with acceptability >= 1%": int((table["Acceptability (%)"] >= 1).sum()),
               "Cells with non-zero acceptability": int(len(table))}
    for j, x in enumerate(S.factors(T.tech)):
        q = np.percentile(real[:, j], [5, 50, 95])
        summary[f"{S.FACTOR_NAMES[T.tech][x]} winner P5/P50/P95"] = f"{q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f}"
    if ref_cells is not None:
        summary["Decision changed vs weights-only, same w (%)"] = float(100 * np.mean(cells != ref_cells))
    return table, summary


def run(designs, models, out_dir, n=N_DRAWS):
    """Write TableS9_cells.csv, TableS9_summary.csv and TableS9_models.csv to out_dir.
    `designs` and `models` are the design data and final models of run_analysis.py."""
    out = Path(out_dir)
    tables, summaries, info = [], [], []
    for it, tech in enumerate(S.TECHNOLOGIES):
        T = Technology(tech, models, designs)
        for m in T.mods:
            info.append({"Technology": tech, "Response": m["response"], "Terms": "+".join(m["terms"]),
                         "n": m["n"], "p": m["p"], "Residual df (t draws)": m["df_resid"], "s": m["s"],
                         "Pure-error df": m["df_pure_error"], "p LOF": m["p_LOF"]})
        W = np.random.default_rng(SEED + 10_000 * it).dirichlet(np.ones(3), size=n)
        W_equal = np.full((n, 3), 1.0 / 3.0)
        betas_t = T.draw_t(np.random.default_rng(SEED + 10_000 * it + 1), n)
        betas_bs = T.draw_bootstrap(np.random.default_rng(SEED + 10_000 * it + 2), n)
        fixed = T.fixed(n)
        gA, fA = T.winners(W, fixed)
        cells_A = T.cell[gA]
        g0, _ = T.winners(W_equal[:1], [B[:, :1] for B in fixed])
        equal_cell = T.cell_names[T.cell[g0[0]]]
        versions = [("A weights only (beta fixed)", gA, fA, None),
                    ("B model only (w = 1:1:1, beta ~ t)", *T.winners(W_equal, betas_t), None),
                    ("C weights + beta ~ t (main)", *T.winners(W, betas_t), cells_A),
                    ("D weights + beta joint bootstrap", *T.winners(W, betas_bs), cells_A)]
        for name, g, f, ref in versions:
            table, summary = summarise(T, name, g, f, ref)
            summary["Equal-weight cell with beta_hat (grid)"] = equal_cell
            if name.startswith("B"):
                names = np.array(T.cell_names, dtype=object)
                summary["Equal-weight cell kept under model uncertainty (%)"] = float(
                    100 * np.mean(names[T.cell[g]] == equal_cell))
            tables.append(table)
            summaries.append(summary)
    pd.concat(tables, ignore_index=True).to_csv(out / "TableS9_cells.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "TableS9_summary.csv", index=False)
    pd.DataFrame(info).to_csv(out / "TableS9_models.csv", index=False)
