"""Statistical distinguishability of the front solutions from the recommendation (Scheffé bound
with Šidák control) and model-based operating region (Section 2.6; Tables S5-S6)."""
import math

import numpy as np
import pandas as pd
from scipy import stats

import settings as S
import core as C


def scheffe_critical(model):
    """sqrt(p F(1 - alpha_r; p, nu)) with alpha_r = 1 - (1 - alpha)^(1/3)."""
    a_r = C.per_response_level(S.ALPHA, len(S.RESPONSES), S.JOINT_COVERAGE)
    return math.sqrt(model["p"] * float(stats.f.ppf(1.0 - a_r, model["p"], model["df_resid"])))


def differences_from(model, X, x_ref):
    """Predicted differences from x_ref and their exact standard errors."""
    D = C.model_matrix(X, model["terms"]) - C.model_matrix(np.atleast_2d(x_ref), model["terms"])
    var = np.einsum("ij,jk,ik->i", D, model["cov_beta"], D)
    return D @ model["beta"], np.sqrt(np.maximum(var, 0.0))


def relevance(models, fronts, validation, recommended):
    """T07 (each front solution against the recommendation) and T08 (summary)."""
    tables, summary = [], []
    a_r = C.per_response_level(S.ALPHA, len(S.RESPONSES), S.JOINT_COVERAGE)
    for tech in S.TECHNOLOGIES:
        X = fronts[tech]["X"]
        x_ref = recommended[tech]["x"]
        treatments = [t for t in S.VALIDATION_TREATMENTS if t.startswith(tech + "-")]
        val = validation[validation["treatment"].isin(treatments)]
        detectable = np.zeros(len(X), dtype=bool)
        frame = {"Technology": tech, "Solution": np.arange(1, len(X) + 1)}
        for response in S.RESPONSES:
            model = models[(tech, response)]
            f = S.PRESENTATION_FACTOR[response]
            delta, se = differences_from(model, X, x_ref)
            crit = scheffe_critical(model)
            t_simple = float(stats.t.ppf(1.0 - S.ALPHA / 2.0, model["df_resid"]))
            signif = np.abs(delta) > crit * se
            detectable |= signif
            frame[f"Delta {S.response_column(response)}"] = delta * f
            frame[f"SE Delta {response}"] = se * f
            frame[f"CI95 lower {response}"] = (delta - t_simple * se) * f
            frame[f"CI95 upper {response}"] = (delta + t_simple * se) * f
            frame[f"Detectable {response} (simultaneous)"] = signif
            frame[f"Detectable {response} (unadjusted)"] = np.abs(delta) > t_simple * se
            frame[f"Technologically important {response}"] = "threshold not defined"
            Y = fronts[tech]["Y"][:, S.RESPONSES.index(response)] * f
            _, se_mean, _, _ = C.interval(model, X, S.ALPHA, new_observation=False)
            _, se_pred, _, _ = C.interval(model, X, S.ALPHA, new_observation=True)
            sd = val.groupby("treatment")[response].std(ddof=1)
            df = val.groupby("treatment")[response].count() - 1
            summary.append({
                "Technology": tech, "Response": response, "Front range": float(np.ptp(Y)),
                "Mean 95% CI half-width (mean response)": float(np.mean(t_simple * se_mean) * f),
                "Mean 95% PI half-width (new run)": float(np.mean(t_simple * se_pred) * f),
                "Max |difference| vs recommended": float(np.max(np.abs(delta)) * f),
                "Mean SE of difference": float(np.mean(se) * f),
                "Scheffe critical value": crit, "Unadjusted critical value (t)": t_simple,
                "Model parameters (p)": int(model["p"]),
                "Minimum detectable difference (simultaneous)": float(np.mean(crit * se) * f),
                "Minimum detectable difference (unadjusted)": float(np.mean(t_simple * se) * f),
                "Solutions detectably different (n)": int(signif.sum()),
                "Solutions detectably different (%)": 100.0 * float(signif.mean()),
                "Solutions detectably different, unadjusted (%)": 100.0 * float(
                    np.mean(np.abs(delta) > t_simple * se)),
                "Validation replicate SD of this technology": float(sd.mean()) * f,
                "Validation SD df per treatment": ", ".join(str(int(g)) for g in df),
                "Validation treatments used": ", ".join(treatments),
                "Multiplicity control": "Scheffe over the whole domain; Sidak across the three "
                                        f"responses (alpha_r = {a_r:.5f})"})
        frame["Statistically distinguishable from recommended"] = detectable
        frame["Not statistically distinguishable from recommended (all three responses)"] = ~detectable
        table = pd.DataFrame(frame)
        R = C.coded_to_real(tech, X)
        for j, x in enumerate(S.factors(tech)):
            table[S.factor_column(tech, x)] = R[:, j]
        tables.append(table)
    return pd.concat(tables, ignore_index=True), pd.DataFrame(summary)


# ------------------------------------------------------------------------------------------------
# Model-based operating region (Eq. 6)
# ------------------------------------------------------------------------------------------------
def _point_in_region(models, tech, x, weights, a_ind, D_max):
    """Membership of the recommended condition itself (it is not a grid node)."""
    ok = True
    for r in S.RESPONSES:
        model = models[(tech, r)]
        L, _ = S.DESIRABILITY_LIMITS[tech][r]
        se = np.sqrt(C.prediction_variance(model, x, new_observation=True))
        t = float(stats.t.ppf(1.0 - a_ind, model["df_resid"]))
        ok &= bool((C.predict(model, x) - t * se)[0] >= L)
    loss = 1.0 - float(C.desirability_at(models, tech, x, weights)[2][0]) / max(D_max, 1e-12)
    return bool(ok and loss <= S.MAX_LOSS)


def connected_component(mask, n, seed_index, k):
    """Face-connected component of the mask (2k neighbours) that contains the seed cell."""
    if not mask[seed_index]:
        return np.zeros_like(mask)
    shape = (n,) * k
    steps = []
    for axis in range(k):
        for sign in (1, -1):
            d = [0] * k
            d[axis] = sign
            steps.append(d)
    inside = np.zeros_like(mask)
    stack = [seed_index]
    inside[seed_index] = True
    while stack:
        coords = np.unravel_index(stack.pop(), shape)
        for d in steps:
            nb = [c + dc for c, dc in zip(coords, d)]
            if all(0 <= c < n for c in nb):
                j = int(np.ravel_multi_index(nb, shape))
                if mask[j] and not inside[j]:
                    inside[j] = True
                    stack.append(j)
    return inside


def operating_region(models, tech, x_rec, weights, D_rec, method=S.JOINT_COVERAGE, max_loss=S.MAX_LOSS):
    """Grid points whose one-sided prediction bounds exceed every L_i and whose desirability loss
    is at most max_loss; connected component containing the recommendation."""
    n = S.n_grid(S.N_REGION, tech)
    X = C.regular_grid(tech, n)
    a_ind = C.per_response_level(S.ALPHA, len(S.RESPONSES), method)
    meets = np.ones(len(X), dtype=bool)
    for r in S.RESPONSES:
        model = models[(tech, r)]
        L, _ = S.DESIRABILITY_LIMITS[tech][r]
        se = np.sqrt(C.prediction_variance(model, X, new_observation=True))
        t = float(stats.t.ppf(1.0 - a_ind, model["df_resid"]))
        meets &= C.predict(model, X) - t * se >= L
    Y, d, D = C.desirability_at(models, tech, X, weights)
    D_max = float(max(D_rec, D.max()))
    loss = 1.0 - D / max(D_max, 1e-12)
    meets_D = loss <= max_loss
    raw = meets & meets_D
    seed = int(np.argmin(((X - np.asarray(x_rec)) ** 2).sum(axis=1)))
    inside = connected_component(raw, n, seed, S.n_factors(tech))
    R = C.coded_to_real(tech, X)
    info = {"Technology": tech, "Relative desirability loss allowed": max_loss,
            "Joint coverage method": method, "Nominal joint confidence (%)": 100.0 * (1.0 - S.ALPHA),
            "Individual one-sided level per response": a_ind, "Grid points": int(len(X)),
            "Grid per axis": n, "Points meeting prediction bounds": int(meets.sum()),
            "Points within desirability loss": int(meets_D.sum()),
            "Points meeting both criteria": int(raw.sum()),
            "Points in robust region (connected component)": int(inside.sum()),
            "Points in disconnected islands": int(raw.sum() - inside.sum()),
            "Points in robust region": int(inside.sum()),
            "Volume share of the domain (%)": 100.0 * float(inside.mean()),
            "Max desirability loss allowed (%)": 100.0 * max_loss,
            "Maximum desirability used (continuous optimum)": D_rec,
            "Recommended condition inside region": _point_in_region(
                models, tech, np.asarray(x_rec).reshape(1, -1), weights, a_ind, D_max)}
    for j, x in enumerate(S.factors(tech)):
        col = S.factor_column(tech, x)
        info[f"{col} min"] = float(R[inside, j].min()) if inside.any() else np.nan
        info[f"{col} max"] = float(R[inside, j].max()) if inside.any() else np.nan
    if inside.any():
        for j, r in enumerate(S.RESPONSES):
            f = S.PRESENTATION_FACTOR[r]
            info[f"{r} min ({S.RESPONSE_UNITS[r]})"] = float(Y[inside, j].min() * f)
            info[f"{r} max ({S.RESPONSE_UNITS[r]})"] = float(Y[inside, j].max() * f)
    return {"X": X, "R": R, "inside": inside, "n": n, "D": D, "loss": loss, "Y": Y,
            "info": info, "a_ind": a_ind}


def operating_regions(models, recommended):
    """T09 (main case, 5/15 % loss and Bonferroni) and S15 (grid points of the main region)."""
    regions, rows, points = {}, [], []
    weights = S.SCENARIOS["1:1:1"]
    for tech in S.TECHNOLOGIES:
        x_rec, D_rec = recommended[tech]["x"], float(recommended[tech]["D"])
        region = operating_region(models, tech, x_rec, weights, D_rec)
        regions[tech] = region
        rows.append(region["info"])
        for loss in S.LOSSES:
            if abs(loss - S.MAX_LOSS) > 1e-12:
                rows.append(operating_region(models, tech, x_rec, weights, D_rec, max_loss=loss)["info"])
        rows.append(operating_region(models, tech, x_rec, weights, D_rec, method="bonferroni")["info"])
        inside = region["inside"]
        frame = pd.DataFrame(region["R"][inside],
                             columns=[S.factor_column(tech, x) for x in S.factors(tech)])
        frame.insert(0, "Technology", tech)
        for j, x in enumerate(S.factors(tech)):
            frame[f"{x} (coded)"] = region["X"][inside, j]
        for j, r in enumerate(S.RESPONSES):
            model = models[(tech, r)]
            f = S.PRESENTATION_FACTOR[r]
            frame[S.response_column(r)] = region["Y"][inside, j] * f
            t = float(stats.t.ppf(1.0 - region["a_ind"], model["df_resid"]))
            se = np.sqrt(C.prediction_variance(model, region["X"][inside], True))
            frame[f"{r} joint lower bound"] = (region["Y"][inside, j] - t * se) * f
        frame["D (within technology)"] = region["D"][inside]
        frame["Relative desirability loss"] = region["loss"][inside]
        points.append(frame)
    return regions, pd.DataFrame(rows), pd.concat(points, ignore_index=True)
