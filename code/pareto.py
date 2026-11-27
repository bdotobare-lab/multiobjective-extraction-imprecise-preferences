"""Three-objective Pareto front (NSGA-II, local refinement, external dominance checks), individual
optima and preference scenarios selected on the front (Section 2.4; Table 3)."""
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.optimize import minimize as pymoo_minimize
from pymoo.termination import get_termination
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

import settings as S
import core as C


def non_dominated(F):
    """Indices of the non-dominated rows of F (objectives to minimise)."""
    return NonDominatedSorting().do(np.asarray(F, dtype=float), only_non_dominated_front=True)


def objectives(models, tech, X):
    """The three responses are maximised; pymoo minimises their negatives."""
    return -C.predict_responses(models, tech, X)


class ExtractionProblem(Problem):
    def __init__(self, models, tech):
        lim = C.domain_bounds(tech)
        self.models, self.tech = models, tech
        super().__init__(n_var=S.n_factors(tech), n_obj=3, n_ieq_constr=0,
                         xl=lim[:, 0].copy(), xu=lim[:, 1].copy())

    def _evaluate(self, X, out, *args, **kwargs):
        out["F"] = objectives(self.models, self.tech, np.atleast_2d(X))


def _improve(models, tech, x, f_x, k, maxiter, ftol):
    """Minimise objective k subject to not worsening the other two (SLSQP)."""
    lim = C.domain_bounds(tech)
    obj = lambda z: objectives(models, tech, np.atleast_2d(z))[0]
    cons = [{"type": "ineq", "fun": (lambda z, j=j, f=f_x: f[j] - obj(z)[j])}
            for j in range(3) if j != k]
    res = minimize(lambda z: float(obj(z)[k]), x, method="SLSQP", bounds=[tuple(f) for f in lim],
                   constraints=cons, options={"maxiter": maxiter, "ftol": ftol})
    z = np.clip(res.x, lim[:, 0], lim[:, 1])
    return z, obj(z)


def refine(models, tech, X, passes=3, tol=1e-12):
    """Push each NSGA-II solution onto the front: improve one objective at a time without
    worsening the others, until no objective can be improved."""
    out = []
    for x in X:
        y = np.asarray(x, dtype=float).copy()
        for _ in range(passes):
            moved = False
            for k in range(3):
                f_y = objectives(models, tech, np.atleast_2d(y))[0]
                z, f_z = _improve(models, tech, y, f_y, k, 150, 1e-14)
                if np.all(f_z <= f_y + tol) and np.any(f_z < f_y - tol):
                    y, moved = z, True
            if not moved:
                break
        out.append(y)
    return np.array(out)


def grid_dominance_check(F, grid_F, tol=1e-9):
    """True for solutions not dominated by any point of the dense grid."""
    keep = np.ones(len(F), dtype=bool)
    for start in range(0, len(grid_F), 4000):
        G = grid_F[start:start + 4000]
        for i in np.flatnonzero(keep):
            f = F[i]
            if np.any(np.all(G <= f + tol, axis=1) & np.any(G < f - tol, axis=1)):
                keep[i] = False
    return keep


def local_dominance_check(models, tech, X, F, tol=1e-9):
    """True for solutions that no constrained local search can dominate."""
    keep = np.ones(len(X), dtype=bool)
    for i in range(len(X)):
        for k in range(F.shape[1]):
            _, f_y = _improve(models, tech, X[i], F[i], k, 200, 1e-12)
            if np.all(f_y <= F[i] + tol) and np.any(f_y < F[i] - tol):
                keep[i] = False
                break
    return keep


def build_front(models, tech):
    """Verified Pareto front: union of three NSGA-II runs, local refinement, dense-grid and
    local dominance checks."""
    grid = C.regular_grid(tech, S.n_grid(S.N_DENSE, tech))
    grid_F = objectives(models, tech, grid)
    runs = []
    for seed in S.NSGA_SEEDS:
        res = pymoo_minimize(ExtractionProblem(models, tech), NSGA2(pop_size=S.NSGA_POPULATION),
                             get_termination("n_gen", S.NSGA_GENERATIONS), seed=seed, verbose=False)
        runs.append(np.atleast_2d(res.X))
    lim = C.domain_bounds(tech)
    X = np.unique(np.round(np.vstack(runs), 8), axis=0)
    X = np.clip(X, lim[:, 0], lim[:, 1])
    X = X[non_dominated(objectives(models, tech, X))]
    X = np.unique(np.round(refine(models, tech, X), 10), axis=0)
    F = objectives(models, tech, X)
    nd = non_dominated(F)
    X, F = X[nd], F[nd]
    keep = grid_dominance_check(F, grid_F)
    keep_local = local_dominance_check(models, tech, X[keep], F[keep])
    keep[np.flatnonzero(keep)[~keep_local]] = False
    return {"tech": tech, "X": X[keep], "Y": -F[keep]}


def front_table(front):
    """S08: verified front in coded and real units with predicted responses."""
    tech, X, Y = front["tech"], front["X"], front["Y"]
    R = C.coded_to_real(tech, X)
    table = pd.DataFrame({"Technology": tech, "Solution": np.arange(1, len(X) + 1)})
    for j, x in enumerate(S.factors(tech)):
        table[f"{x} (coded)"] = X[:, j]
    for j, x in enumerate(S.factors(tech)):
        table[S.factor_column(tech, x)] = R[:, j]
    for j, r in enumerate(S.RESPONSES):
        table[S.response_column(r)] = Y[:, j] * S.PRESENTATION_FACTOR[r]
    return table


def front_dimensionality(front):
    """S09: PCA variance shares of the decision variables and ranges along the front."""
    tech, X, Y = front["tech"], front["X"], front["Y"]
    lim = C.domain_bounds(tech)
    Xn = (X - lim[:, 0]) / (lim[:, 1] - lim[:, 0])
    centred = Xn - Xn.mean(axis=0)
    k = S.n_factors(tech)
    _, sv, _ = np.linalg.svd(centred, full_matrices=False)
    share = (sv ** 2) / (sv ** 2).sum()
    share = np.concatenate([share[:k], np.full(max(0, 3 - k), np.nan)])
    R = C.coded_to_real(tech, X)
    info = {"Technology": tech, "Verified solutions": len(X), "PC1 variance share": float(share[0]),
            "PC2 variance share": float(share[1]), "PC3 variance share": float(share[2])}
    for j, x in enumerate(S.factors(tech)):
        name = S.FACTOR_NAMES[tech][x]
        info[f"{name} range{S.unit_suffix(tech, x)}"] = float(np.ptp(R[:, j]))
        info[f"{name} min"] = float(R[:, j].min())
        info[f"{name} max"] = float(R[:, j].max())
    for j, r in enumerate(S.RESPONSES):
        info[f"{r} range ({S.RESPONSE_UNITS[r]})"] = float(
            (Y[:, j].max() - Y[:, j].min()) * S.PRESENTATION_FACTOR[r])
    return info


# ------------------------------------------------------------------------------------------------
# Individual optima (T03)
# ------------------------------------------------------------------------------------------------
def active_factors(models, tech, response):
    terms = models[(tech, response)]["terms"]
    return [x for x in S.factors(tech) if any(x in t for t in terms)]


def maximise_in_domain(function, tech, active):
    """Differential evolution over the active factors; inactive factors at their centre."""
    lim = C.domain_bounds(tech)
    k = S.n_factors(tech)
    idx = [S.factors(tech).index(a) for a in active]

    def objective(v):
        x = np.zeros(k)
        x[idx] = v
        return -float(function(x.reshape(1, k))[0])

    res = differential_evolution(objective, bounds=[tuple(lim[i]) for i in idx], seed=S.SEED,
                                 tol=1e-12, atol=1e-14, maxiter=2000, popsize=30, polish=True,
                                 init="sobol")
    x = np.zeros(k)
    x[idx] = res.x
    return x


def range_over_free_factors(model, tech, x_base, free, n=81):
    """Range of a response when the factors not identified by the optimum sweep Omega."""
    if not free:
        v = float(C.predict(model, np.atleast_2d(x_base))[0])
        return v, v
    lim = C.domain_bounds(tech)
    idx = [S.factors(tech).index(a) for a in free]
    axes = [np.linspace(lim[i, 0], lim[i, 1], n) for i in idx]
    mesh = np.array(np.meshgrid(*axes, indexing="ij")).reshape(len(idx), -1).T
    P = np.tile(np.asarray(x_base, dtype=float), (len(mesh), 1))
    P[:, idx] = mesh
    values = C.predict(model, P)
    return float(values.min()), float(values.max())


def individual_optima(models):
    """T03: maximum of each response over Omega."""
    rows = []
    for tech in S.TECHNOLOGIES:
        for response in S.RESPONSES:
            active = active_factors(models, tech, response)
            missing = [x for x in S.factors(tech) if x not in active]
            model = models[(tech, response)]
            X = maximise_in_domain(lambda P: C.predict(model, P), tech, active).reshape(1, -1)
            real = C.coded_to_real(tech, X)[0]
            row = {"Technology": tech, "Maximised response": response}
            for j, x in enumerate(S.factors(tech)):
                row[S.factor_column(tech, x)] = (round(float(real[j]), 3) if x in active
                                                 else "not identified")
                row[f"{x} (coded)"] = round(float(X[0, j]), 4) if x in active else "not identified"
            for r in S.RESPONSES:
                model_r = models[(tech, r)]
                f = S.PRESENTATION_FACTOR[r]
                free = [x for x in missing if x in active_factors(models, tech, r)]
                lo, hi = range_over_free_factors(model_r, tech, X[0], free)
                row[f"{r} ({S.RESPONSE_UNITS[r]})"] = (
                    round(float(C.predict(model_r, X)[0] * f), 4) if not free else np.nan)
                row[f"{r} min ({S.RESPONSE_UNITS[r]})"] = round(lo * f, 4)
                row[f"{r} max ({S.RESPONSE_UNITS[r]})"] = round(hi * f, 4)
                row[f"{r} identified"] = not free
            _, _, lo_pi, hi_pi = C.interval(model, X, S.ALPHA, new_observation=True)
            row["95% PI lower (maximised response)"] = float(lo_pi[0] * S.PRESENTATION_FACTOR[response])
            row["95% PI upper (maximised response)"] = float(hi_pi[0] * S.PRESENTATION_FACTOR[response])
            row["Factors not identified"] = ", ".join(missing) or "-"
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# Preference scenarios on the front (T04, T05, T06, S09)
# ------------------------------------------------------------------------------------------------
def condition_row(tech, label, sel, source):
    row = {"Technology": tech, "Scenario (YR:WAC:SOL)": label, "Source": source}
    for j, x in enumerate(S.factors(tech)):
        row[f"Factor {j + 1}"] = S.FACTOR_NAMES[tech][x]
        row[f"Factor {j + 1} unit"] = S.FACTOR_UNITS[tech][x]
        row[f"Factor {j + 1} value"] = float(sel["real"][j])
    for j, x in enumerate(S.factors(tech)):
        row[f"{x} (coded)"] = float(sel["x"][j])
    for j, r in enumerate(S.RESPONSES):
        row[S.response_column(r)] = float(sel["Y"][j] * S.PRESENTATION_FACTOR[r])
    for j, r in enumerate(S.RESPONSES):
        row[f"d({r})"] = float(sel["d"][j])
    row["D (within technology)"] = float(sel["D"])
    return row


def scenarios(models, fronts):
    """T04 (selection on the front), T05 (equal weights, with the continuous check) and S09
    (front selection against the continuous optimum of D)."""
    rows, contrast, recommended = [], [], []
    for tech in S.TECHNOLOGIES:
        front = fronts[tech]
        for label, weights in S.SCENARIOS.items():
            sel = C.select_on_front(front, models, weights)
            rows.append(condition_row(tech, label, sel, "Pareto front selection"))
            cont = C.continuous_optimum(models, tech, weights)
            dist = float(np.min(np.sqrt(((front["X"] - np.asarray(cont["x"])) ** 2).sum(axis=1))))
            c = {"Technology": tech, "Scenario (YR:WAC:SOL)": label,
                 "D on front": sel["D"], "D continuous optimum": cont["D"],
                 "D gap (continuous - front)": cont["D"] - sel["D"],
                 "Relative D gap (%)": 100.0 * (cont["D"] - sel["D"]) / max(cont["D"], 1e-12),
                 "Distance continuous optimum to front (coded)": dist,
                 "Continuous optimum lies on the verified front": bool(dist < 0.05)}
            for j, x in enumerate(S.factors(tech)):
                c[f"{x} front"] = float(sel["x"][j])
                c[f"{x} continuous"] = float(cont["x"][j])
            contrast.append(c)
            if label == "1:1:1":
                recommended += [condition_row(tech, label, sel, "Pareto front selection"),
                                condition_row(tech, label, cont, "Continuous check")]
    return pd.DataFrame(rows), pd.DataFrame(recommended), pd.DataFrame(contrast)


def physical_comparison(scenario_table):
    """T06: HWE against USAE in physical units for each scenario."""
    rows = []
    for label in S.SCENARIOS:
        sub = scenario_table[scenario_table["Scenario (YR:WAC:SOL)"] == label]
        row = {"Scenario (YR:WAC:SOL)": label}
        for r in S.RESPONSES:
            v = {t: float(sub[sub["Technology"] == t][S.response_column(r)].iloc[0])
                 for t in S.TECHNOLOGIES}
            row[f"{r} HWE"], row[f"{r} USAE"] = v["HWE"], v["USAE"]
            row[f"{r} difference (HWE - USAE)"] = v["HWE"] - v["USAE"]
        rows.append(row)
    return pd.DataFrame(rows)
