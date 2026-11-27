"""Data loading, response surface models, desirability, domain grids and operational cells."""
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from scipy.optimize import differential_evolution
from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor

import settings as S

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESPONSE_COLUMNS = {"YR_fraction": "YR", "WAC_g_g": "WAC", "SOL_pct": "SOL"}


# ------------------------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------------------------
def point_type(row, tol=1e-6):
    nz = int(np.sum(np.abs(row) > tol))
    return {0: "central", 1: "axial", len(row): "factorial"}.get(nz, "other")


def load_design(tech, data_dir=DATA_DIR):
    """Design runs with coded factors (x1, x2[, x3]) and the design point type."""
    data = pd.read_csv(Path(data_dir) / f"design_{tech}.csv", float_precision="round_trip")
    data = data.rename(columns=RESPONSE_COLUMNS)
    for x in S.factors(tech):
        column, centre, step = S.CODING[tech][x]
        data[x] = (data[column] - centre) / step
    data["point_type"] = [point_type(r) for r in data[list(S.factors(tech))].to_numpy(float)]
    return data


def load_validation(data_dir=DATA_DIR):
    data = pd.read_csv(Path(data_dir) / "validation.csv", float_precision="round_trip")
    return data.rename(columns=RESPONSE_COLUMNS)


# ------------------------------------------------------------------------------------------------
# Response surface models (coded factors; YR as a fraction)
# ------------------------------------------------------------------------------------------------
def statsmodels_name(term):
    if term.endswith("^2"):
        return f"I({term[:2]} ** 2)"
    if len(term) == 4 and term[0] == "x" and term[2] == "x":
        return f"{term[:2]}:{term[2:]}"
    return term


def term_column(X, term):
    def col(name):
        return X[:, int(name[1:]) - 1]
    if term.endswith("^2"):
        c = col(term[:-2])
        return c * c
    if len(term) == 4 and term[0] == "x" and term[2] == "x":
        return col(term[:2]) * col(term[2:])
    return col(term)


def model_matrix(X, terms):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    return np.column_stack([np.ones(len(X))] + [term_column(X, t) for t in terms])


def is_hierarchical(terms):
    s = set(terms)
    for t in terms:
        if t.endswith("^2") and t[:2] not in s:
            return False
        if len(t) == 4 and t[0] == "x" and t[2] == "x" and (t[:2] not in s or t[2:] not in s):
            return False
    return True


def pure_error(X, y):
    """Sum of squares and degrees of freedom of pure error from replicated conditions."""
    keys = [tuple(np.round(row, 6)) for row in X]
    ss, df = 0.0, 0
    for key, n in Counter(keys).items():
        if n > 1:
            yy = y[[i for i, k in enumerate(keys) if k == key]]
            ss += float(((yy - yy.mean()) ** 2).sum())
            df += n - 1
    return ss, df


def fit_model(data, response, terms, tech):
    """OLS fit (statsmodels) with lack of fit against pure error and residual diagnostics."""
    frame = data[list(S.factors(tech)) + [response]].copy()
    formula = f"{response} ~ " + " + ".join(statsmodels_name(t) for t in terms)
    result = smf.ols(formula, data=frame).fit()
    X = data[list(S.factors(tech))].to_numpy(float)
    y = data[response].to_numpy(float)
    M = model_matrix(X, terms)
    n, p = M.shape
    names = ["Intercept"] + [statsmodels_name(t) for t in terms]
    beta = result.params.reindex(names).to_numpy(float)
    cov_beta = result.cov_params().reindex(index=names, columns=names).to_numpy(float)

    influence = OLSInfluence(result)
    h = np.asarray(influence.hat_matrix_diag, dtype=float)
    resid = np.asarray(result.resid, dtype=float)
    sse = float(result.ssr)
    sst = float(((y - y.mean()) ** 2).sum())
    press = float(np.sum((resid / (1.0 - h)) ** 2))

    ss_pe, df_pe = pure_error(X, y)
    df_resid = n - p
    ss_lof, df_lof = sse - ss_pe, df_resid - df_pe
    if df_lof > 0 and df_pe > 0 and ss_pe > 0:
        F_lof = (ss_lof / df_lof) / (ss_pe / df_pe)
        p_lof = float(stats.f.sf(F_lof, df_lof, df_pe))
    else:
        F_lof, p_lof = np.nan, np.nan
    vif = ({terms[j - 1]: float(variance_inflation_factor(M, j)) for j in range(1, p)}
           if p > 2 else {})
    return {
        "tech": tech, "response": response, "terms": list(terms), "result": result,
        "beta": beta, "cov_beta": cov_beta, "n": n, "p": p, "df_resid": df_resid,
        "R2": float(result.rsquared), "R2adj": float(result.rsquared_adj),
        "R2pred": 1.0 - press / sst, "PRESS": press, "SSE": sse,
        "s": float(np.sqrt(result.mse_resid)), "MSE": float(result.mse_resid),
        "F_model": float(result.fvalue), "p_model": float(result.f_pvalue),
        "SS_pure_error": ss_pe, "df_pure_error": df_pe, "F_LOF": F_lof, "p_LOF": p_lof,
        "df_LOF": df_lof, "shapiro_p": float(stats.shapiro(resid).pvalue),
        "cook": np.asarray(influence.cooks_distance[0], dtype=float), "resid": resid,
        "resid_student": np.asarray(influence.resid_studentized_external, dtype=float),
        "leverage": h, "vif": vif, "fitted": np.asarray(result.fittedvalues, dtype=float),
        "hierarchical": is_hierarchical(terms),
    }


def predict(model, X):
    return model_matrix(X, model["terms"]) @ model["beta"]


def prediction_variance(model, X, new_observation=False):
    """f'Vf for the mean response; MSE + f'Vf for a new extraction."""
    M = model_matrix(X, model["terms"])
    var = np.einsum("ij,jk,ik->i", M, model["cov_beta"], M)
    return var + model["MSE"] if new_observation else var


def interval(model, X, alpha=S.ALPHA, new_observation=False):
    mean = predict(model, X)
    se = np.sqrt(prediction_variance(model, X, new_observation))
    t = float(stats.t.ppf(1.0 - alpha / 2.0, model["df_resid"]))
    return mean, se, mean - t * se, mean + t * se


def meets_requirements(model, alpha=S.ALPHA):
    """Model significant (p <= alpha) and no significant lack of fit (p > alpha)."""
    significant = bool(model["p_model"] <= alpha)
    no_lof = bool(np.isnan(model["p_LOF"]) or model["p_LOF"] > alpha)
    return significant and no_lof, significant, no_lof


def removable_terms(model, terms, alpha):
    """Non-significant terms whose removal keeps hierarchy, by decreasing p-value."""
    out = []
    for t in terms:
        rest = [u for u in terms if u != t]
        if not rest or not is_hierarchical(rest):
            continue
        p = float(model["result"].pvalues[statsmodels_name(t)])
        if p > alpha:
            out.append((p, t))
    out.sort(reverse=True)
    return out


def select_model(data, response, tech, alpha=S.ALPHA):
    """Hierarchical backward elimination from the full quadratic model; the most parsimonious
    specification that is significant and free of lack of fit is retained (Section 2.3)."""
    terms = S.full_quadratic_terms(tech)
    trace, fitted = [], []
    step = 0
    while True:
        model = fit_model(data, response, terms, tech)
        ok, significant, no_lof = meets_requirements(model, alpha)
        removable = removable_terms(model, terms, alpha)
        fitted.append(model)
        trace.append({
            "Step": step, "Removed term": "-" if step == 0 else trace[-1]["Next term removed"],
            "Terms": ", ".join(terms), "k": len(terms), "R2": model["R2"], "R2 adj": model["R2adj"],
            "p model": model["p_model"], "p lack of fit": model["p_LOF"],
            "Model significant": significant, "No lack of fit": no_lof,
            "Meets acceptance requirements": ok,
            "Non-significant terms retained": sum(
                1 for t in terms if float(model["result"].pvalues[statsmodels_name(t)]) > alpha),
            "R2 pred (secondary diagnostic)": model["R2pred"],
            "PRESS (secondary diagnostic)": model["PRESS"],
            "Next term removed": removable[0][1] if removable else "-",
        })
        if not removable:
            break
        terms = [u for u in terms if u != removable[0][1]]
        step += 1
    acceptable = [i for i, row in enumerate(trace) if row["Meets acceptance requirements"]]
    if not acceptable:
        raise RuntimeError(f"{tech} {response}: no specification meets the requirements.")
    final = fitted[acceptable[-1]]
    trace = pd.DataFrame(trace)
    trace["Selected"] = [i == acceptable[-1] for i in range(len(trace))]
    final["trace"] = trace
    return final


def select_model_press(data, response, tech):
    """Alternative specification (sensitivity only): backward elimination maximising R2 pred."""
    terms = S.full_quadratic_terms(tech)
    current = fit_model(data, response, terms, tech)
    while True:
        candidates = []
        for t in terms:
            rest = [u for u in terms if u != t]
            if not rest or not is_hierarchical(rest):
                continue
            candidates.append((fit_model(data, response, rest, tech), t))
        if not candidates:
            break
        candidates.sort(key=lambda z: (-z[0]["R2pred"], len(z[0]["terms"])))
        best, term = candidates[0]
        if best["R2pred"] <= current["R2pred"] + 1e-12:
            break
        terms = [u for u in terms if u != term]
        current = best
    return current


# ------------------------------------------------------------------------------------------------
# Domain, coding and grids
# ------------------------------------------------------------------------------------------------
def domain_bounds(tech, ratio_sensitivity=False):
    source = S.DOMAIN_RATIO_SENSITIVITY_HWE if (ratio_sensitivity and tech == "HWE") else S.DOMAIN[tech]
    return np.array([source[x] for x in S.factors(tech)], dtype=float)


def coded_to_real(tech, X):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    out = np.empty_like(X)
    for j, x in enumerate(S.factors(tech)):
        _, centre, step = S.CODING[tech][x]
        out[:, j] = centre + step * X[:, j]
    return out


def in_domain(tech, X, tol=1e-9):
    lim = domain_bounds(tech)
    X = np.atleast_2d(np.asarray(X, dtype=float))
    return np.all((X >= lim[:, 0] - tol) & (X <= lim[:, 1] + tol), axis=1)


def regular_grid(tech, n, ratio_sensitivity=False):
    lim = domain_bounds(tech, ratio_sensitivity)
    axes = [np.linspace(lim[j, 0], lim[j, 1], n) for j in range(S.n_factors(tech))]
    G = np.meshgrid(*axes, indexing="ij")
    return np.column_stack([g.ravel() for g in G])


def simplex_grid(step=S.SIMPLEX_STEP):
    rows = [(a / step, b / step, (step - a - b) / step)
            for a in range(step + 1) for b in range(step + 1 - a)]
    return np.array(rows, dtype=float)


def domain_widths(tech):
    """Width of Omega for each factor in real units."""
    lim = domain_bounds(tech)
    return [abs(S.CODING[tech][x][2]) * (lim[j, 1] - lim[j, 0]) for j, x in enumerate(S.factors(tech))]


# ------------------------------------------------------------------------------------------------
# Desirability (Eqs. 3-4)
# ------------------------------------------------------------------------------------------------
def predict_responses(models, tech, X):
    """(n x 3) predicted YR (fraction), WAC (g/g), SOL (%)."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    return np.column_stack([predict(models[(tech, r)], X) for r in S.RESPONSES])


def individual_desirability(tech, response, y, s=None):
    s = S.DESIRABILITY_EXPONENT if s is None else float(s)
    L, U = S.DESIRABILITY_LIMITS[tech][response]
    return np.clip((np.asarray(y, dtype=float) - L) / (U - L), 0.0, 1.0) ** s


def desirability_matrix(tech, Y, s=None):
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    return np.column_stack([individual_desirability(tech, r, Y[:, j], s)
                            for j, r in enumerate(S.RESPONSES)])


def global_desirability(d, weights):
    """Weighted geometric mean without additive constant; D = 0 if any weighted d_i = 0."""
    d = np.atleast_2d(np.asarray(d, dtype=float))
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    D = np.ones(len(d))
    for j in range(d.shape[1]):
        if w[j] > 0.0:
            D = D * np.power(d[:, j], w[j])
    D[np.any((d <= 0.0) & (w > 0.0), axis=1)] = 0.0
    return D


def desirability_at(models, tech, X, weights, s=None):
    Y = predict_responses(models, tech, X)
    d = desirability_matrix(tech, Y, s)
    return Y, d, global_desirability(d, weights)


def select_on_front(front, models, weights):
    """Front solution with the highest weighted global desirability."""
    tech, X = front["tech"], front["X"]
    Y, d, D = desirability_at(models, tech, X, weights)
    i = int(np.argmax(D))
    return {"index": i, "x": X[i], "real": coded_to_real(tech, X[i:i + 1])[0],
            "Y": Y[i], "d": d[i], "D": float(D[i]), "D_all": D}


def continuous_optimum(models, tech, weights, seed=S.SEED, ratio_sensitivity=False):
    """Direct maximisation of D over Omega (differential evolution with polishing)."""
    def objective(v):
        return -float(desirability_at(models, tech, np.atleast_2d(v), weights)[2][0])
    lim = domain_bounds(tech, ratio_sensitivity)
    res = differential_evolution(objective, bounds=[tuple(f) for f in lim], seed=seed,
                                 tol=1e-12, atol=1e-14, maxiter=3000, popsize=40,
                                 polish=True, init="sobol")
    X = np.clip(res.x, lim[:, 0], lim[:, 1]).reshape(1, -1)
    Y, d, D = desirability_at(models, tech, X, weights)
    return {"x": X[0], "real": coded_to_real(tech, X)[0], "Y": Y[0], "d": d[0], "D": float(D[0])}


# ------------------------------------------------------------------------------------------------
# Operational cells (Section 2.5)
# ------------------------------------------------------------------------------------------------
def _number_text(v):
    if abs(v - round(v)) < 1e-8:
        return f"{v:.0f}"
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _cell_index(value, width, maximum):
    """floor(value / width); the upper domain boundary belongs to the last interior cell."""
    index = int(math.floor((value + 1e-10 * width) / width))
    if abs(value - maximum) <= 1e-8 * max(1.0, abs(maximum)):
        index = int(math.ceil(maximum / width) - 1)
    return index


def cell_metadata(tech, X, widths=S.CELL_WIDTHS):
    """Cell key of each point, cell intervals/labels/ids, and the real coordinates."""
    real = coded_to_real(tech, X)
    lim = domain_bounds(tech)
    dom = coded_to_real(tech, np.vstack([lim[:, 0], lim[:, 1]]))
    symbols = {"HWE": ("T", "R", "pH"), "USAE": ("t", "A")}[tech]
    keys, meta = [], {}
    for row in real:
        key, intervals, labels = [], [], []
        for j, x in enumerate(S.factors(tech)):
            width = float(widths[tech][x])
            lo_dom, hi_dom = float(dom[0, j]), float(dom[1, j])
            index = _cell_index(float(row[j]), width, hi_dom)
            lower, upper = max(lo_dom, index * width), min(hi_dom, (index + 1) * width)
            if upper <= lower + 1e-12:
                index -= 1
                lower, upper = max(lo_dom, index * width), min(hi_dom, (index + 1) * width)
            key.append(index)
            intervals.append((lower, upper))
            labels.append(f"{symbols[j]} {_number_text(lower)}-{_number_text(upper)}")
        key = tuple(key)
        keys.append(key)
        if key not in meta:
            meta[key] = {"intervals": intervals, "label": "; ".join(labels)}
    for number, key in enumerate(sorted(meta), 1):
        meta[key]["id"] = f"{tech}-C{number:03d}"
    return keys, meta, real


def smaa_winners(log_d, valid, weights, block=2000):
    """Index of the winning point for each weight vector (log D = w . log d)."""
    winners = np.empty(len(weights), dtype=int)
    for start in range(0, len(weights), block):
        end = min(start + block, len(weights))
        winners[start:end] = valid[np.argmax(weights[start:end] @ log_d.T, axis=1)]
    return winners


def per_response_level(alpha, n_responses, method):
    if method == "sidak":
        return 1.0 - (1.0 - alpha) ** (1.0 / n_responses)
    if method == "bonferroni":
        return alpha / n_responses
    raise ValueError(method)
