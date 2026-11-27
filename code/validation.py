"""Experimental validation of the two equal-weight recommendations, HWE-OPT (n = 3) and
USAE-OPT (n = 6): descriptive statistics, Welch t-tests with Holm adjustment, and observed means
against prediction intervals (Section 2.7; Tables 4, S7)."""
import math

import numpy as np
import pandas as pd
from scipy import stats

import settings as S
import core as C


def descriptive(validation):
    """T10: mean, SD and 95 % CI by treatment (YR in %)."""
    rows = []
    for treatment, group in validation.groupby("treatment"):
        row = {"Treatment": treatment, "n": int(len(group))}
        for r in S.RESPONSES:
            v = group[r].to_numpy(float) * S.PRESENTATION_FACTOR[r]
            mean, sd, n = float(v.mean()), float(v.std(ddof=1)), len(v)
            t = float(stats.t.ppf(1.0 - S.ALPHA / 2.0, n - 1))
            row[f"{r} mean ({S.RESPONSE_UNITS[r]})"] = mean
            row[f"{r} SD"] = sd
            row[f"{r} CI95 lower"] = mean - t * sd / math.sqrt(n)
            row[f"{r} CI95 upper"] = mean + t * sd / math.sqrt(n)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("Treatment").reset_index(drop=True)


def holm(p):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float)
    m, adjusted, running = len(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def welch(a, b):
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    diff = float(a.mean() - b.mean())
    t = diff / se
    return {"diff": diff, "se": se, "df": float(df), "t": t, "p": float(2.0 * stats.t.sf(abs(t), df))}


def welch_table(validation):
    """T12: HWE-OPT against USAE-OPT for each response (Welch t, Holm over the three responses;
    pooled Student t as a sensitivity check)."""
    g1, g2 = S.VALIDATION_TREATMENTS
    rows = []
    for r in S.RESPONSES:
        f = S.PRESENTATION_FACTOR[r]
        a = validation.loc[validation["treatment"] == g1, r].to_numpy(float) * f
        b = validation.loc[validation["treatment"] == g2, r].to_numpy(float) * f
        w = welch(a, b)
        half = float(stats.t.ppf(1.0 - S.ALPHA / 2.0, w["df"])) * w["se"]
        rows.append({
            "Response": r, "Unit": S.RESPONSE_UNITS[r],
            "Group 1": g1, "n1": len(a), "Mean 1": float(a.mean()), "SD 1": float(a.std(ddof=1)),
            "Group 2": g2, "n2": len(b), "Mean 2": float(b.mean()), "SD 2": float(b.std(ddof=1)),
            "Difference (group 1 - group 2)": w["diff"], "SE of difference": w["se"],
            "CI95 lower (Welch)": w["diff"] - half, "CI95 upper (Welch)": w["diff"] + half,
            "Welch t": w["t"], "Welch df": w["df"], "p-value (Welch)": w["p"],
            "Variance ratio (larger/smaller)": float(max(a.var(ddof=1), b.var(ddof=1)) /
                                                     min(a.var(ddof=1), b.var(ddof=1))),
            "p-value (Student pooled t, sensitivity)": float(stats.ttest_ind(a, b, equal_var=True).pvalue)})
    table = pd.DataFrame(rows)
    pos = table.columns.get_loc("Variance ratio (larger/smaller)")
    table.insert(pos, "p-value (Holm, three responses)", holm(table["p-value (Welch)"].to_numpy()))
    table.insert(pos + 1, "Significant at 0.05 (Holm)", table["p-value (Holm, three responses)"] < S.ALPHA)
    return table


def observed_vs_predicted(models, validation, recommended, designs):
    """T14 (full) and T16 (compact): observed means at the recommended conditions against the 95 %
    prediction intervals for one new extraction and for the mean of n, with location checks."""
    rows = []
    for treatment in S.VALIDATION_TREATMENTS:
        tech = treatment.split("-")[0]
        x = np.asarray(recommended[tech]["x"], dtype=float).reshape(1, -1)
        real = C.coded_to_real(tech, x)[0]
        Xd = designs[tech][list(S.factors(tech))].to_numpy(float)
        in_omega = bool(C.in_domain(tech, x, tol=1e-6)[0])
        in_design = bool(np.all((x[0] >= Xd.min(axis=0) - 1e-6) & (x[0] <= Xd.max(axis=0) + 1e-6)))
        group = validation[validation["treatment"] == treatment]
        for r in S.RESPONSES:
            model = models[(tech, r)]
            f = S.PRESENTATION_FACTOR[r]
            obs = group[r].to_numpy(float)
            mean = float(obs.mean())
            row = {"Technology": tech, "Treatment": treatment,
                   "Condition source": "recommended condition of this run (equal weights)"}
            for j, xf in enumerate(S.factors(tech)):
                row[S.factor_column(tech, xf)] = real[j]
            pred, _, pi_lo, pi_hi = C.interval(model, x, S.ALPHA, new_observation=True)
            n = int(len(obs))
            var_mean = model["MSE"] / n + float(C.prediction_variance(model, x)[0])
            t = float(stats.t.ppf(1.0 - S.ALPHA / 2.0, model["df_resid"]))
            pim_lo = float(pred[0]) - t * math.sqrt(var_mean)
            pim_hi = float(pred[0]) + t * math.sqrt(var_mean)
            h = float(C.prediction_variance(model, x)[0] / model["MSE"])
            h_max = float(np.max(C.prediction_variance(model, Xd) / model["MSE"]))
            row.update({
                "Inside optimisation domain": in_omega, "Inside sampled design region": in_design,
                "Response": r, "Unit": S.RESPONSE_UNITS[r], "n": n,
                "Observed mean": mean * f, "Observed SD": float(obs.std(ddof=1)) * f,
                "Contrasted with model": True, "Predicted": float(pred[0]) * f,
                "95% PI lower": float(pi_lo[0]) * f, "95% PI upper": float(pi_hi[0]) * f,
                "Relative error (%)": 100.0 * (mean - float(pred[0])) / float(pred[0]),
                "Observed mean within 95% PI": bool(pi_lo[0] <= mean <= pi_hi[0]),
                "95% PI lower (mean of n)": pim_lo * f, "95% PI upper (mean of n)": pim_hi * f,
                "Observed mean within 95% PI (mean of n)": bool(pim_lo <= mean <= pim_hi),
                "Leverage": h, "Max leverage of design runs": h_max, "Leverage / design max": h / h_max,
                "Note": "" if in_design else "extrapolation: outside the region sampled by the design"})
            rows.append(row)
    full = pd.DataFrame(rows)
    yes_no = {True: "yes", False: "no"}
    compact = pd.DataFrame({
        "Treatment": full["Treatment"],
        "Response": full["Response"] + " (" + full["Unit"] + ")",
        "n": full["n"],
        "Observed (mean ± SD)": [f"{m:.2f} ± {d:.2f}" for m, d in zip(full["Observed mean"], full["Observed SD"])],
        "Predicted": full["Predicted"].round(2),
        "95% prediction interval": [f"{a:.2f}–{b:.2f}" for a, b in zip(full["95% PI lower"], full["95% PI upper"])],
        "Relative error (%)": full["Relative error (%)"].round(1),
        "Within interval": full["Observed mean within 95% PI"].map(yes_no),
        "Inside sampled region": full["Inside sampled design region"].map(yes_no),
        "95% PI (mean of n)": [f"{a:.2f}–{b:.2f}" for a, b in
                               zip(full["95% PI lower (mean of n)"], full["95% PI upper (mean of n)"])],
        "Within interval (mean of n)": full["Observed mean within 95% PI (mean of n)"].map(yes_no)})
    return full, compact
