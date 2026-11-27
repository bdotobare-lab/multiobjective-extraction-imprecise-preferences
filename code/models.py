"""Response surface models: selection, coefficients, ANOVA, diagnostics and sensitivity to the
model specification, to the HWE domain and to run USAE-13 (Section 2.3; Tables 1-2, S1-S3)."""
import numpy as np
import pandas as pd
from statsmodels.stats.anova import anova_lm

import settings as S
import core as C
import pareto


def design_sum_x4(designs):
    """Rotatability check of the HWE design (Section 2.3): sum of x^4 per factor (24 if rotatable)."""
    data = designs["HWE"]
    return pd.DataFrame({"Factor": [S.FACTOR_NAMES["HWE"][x] for x in S.factors("HWE")],
                         "Coded variable": list(S.factors("HWE")),
                         "Sum of x^4": [float(np.sum(data[x].to_numpy(float) ** 4)) for x in S.factors("HWE")],
                         "Rotatable design": 24.0})


def final_models(designs):
    """Selected model for each technology and response."""
    return {(t, r): C.select_model(designs[t], r, t) for t in S.TECHNOLOGIES for r in S.RESPONSES}


def anova_table(model):
    """Type II ANOVA plus the lack-of-fit / pure-error partition."""
    anova = anova_lm(model["result"], typ=2).reset_index()
    anova.columns = ["Source", "SS", "df", "F", "p"]
    anova["Source"] = anova["Source"].replace({"Residual": "Residual error"})
    extra = pd.DataFrame({"Source": ["Lack of fit", "Pure error"],
                          "SS": [model["SSE"] - model["SS_pure_error"], model["SS_pure_error"]],
                          "df": [model["df_LOF"], model["df_pure_error"]],
                          "F": [model["F_LOF"], np.nan], "p": [model["p_LOF"], np.nan]})
    return pd.concat([anova, extra], ignore_index=True)


def coefficient_table(model):
    res = model["result"]
    names = ["Intercept"] + [C.statsmodels_name(t) for t in model["terms"]]
    return pd.DataFrame({
        "Technology": model["tech"], "Response": model["response"],
        "Term": ["Intercept"] + list(model["terms"]),
        "Coefficient": [float(res.params[k]) for k in names],
        "Std. error": [float(res.bse[k]) for k in names],
        "t": [float(res.tvalues[k]) for k in names],
        "p-value": [float(res.pvalues[k]) for k in names],
        "VIF": [np.nan] + [model["vif"].get(t, np.nan) for t in model["terms"]],
    })


def quality_row(model):
    return {
        "Technology": model["tech"], "Response": model["response"],
        "Model terms": ", ".join(model["terms"]), "k (terms)": len(model["terms"]),
        "Residual df": model["df_resid"], "R2": model["R2"], "R2 adj": model["R2adj"],
        "R2 pred": model["R2pred"], "PRESS": model["PRESS"], "s": model["s"],
        "F model": model["F_model"], "p model": model["p_model"],
        "F lack of fit": model["F_LOF"], "p lack of fit": model["p_LOF"],
        "Shapiro-Wilk p": model["shapiro_p"], "Max |Cook D|": float(np.max(model["cook"])),
        "Max VIF": float(max(model["vif"].values())) if model["vif"] else np.nan,
        "Hierarchical": bool(model["hierarchical"]),
    }


def model_tables(models, designs):
    """S02, S03, S04, S06, T01 and T17."""
    traces, quality, coefs, anovas, resid = [], [], [], [], []
    for (tech, response), model in models.items():
        trace = model["trace"].copy()
        trace.insert(0, "Response", response)
        trace.insert(0, "Technology", tech)
        traces.append(trace)
        quality.append(quality_row(model))
        coefs.append(coefficient_table(model))
        anova = anova_table(model)
        anova.insert(0, "Response", response)
        anova.insert(0, "Technology", tech)
        anovas.append(anova)
        data = designs[tech]
        for i in range(model["n"]):
            resid.append({"Technology": tech, "Response": response,
                          "Run index": int(data["run_index"].iloc[i]),
                          "Sample": str(data["sample_code"].iloc[i]),
                          "Point type": data["point_type"].iloc[i],
                          "Observed": float(data[response].iloc[i]),
                          "Fitted": float(model["fitted"][i]),
                          "Residual": float(model["resid"][i]),
                          "Ext. studentized residual": float(model["resid_student"][i]),
                          "Leverage": float(model["leverage"][i]),
                          "Cook D": float(model["cook"][i])})
    quality = pd.DataFrame(quality)
    return {
        "S02_model_selection_trace": pd.concat(traces, ignore_index=True),
        "S03_final_model_quality": quality,
        "S04_final_model_ANOVA": pd.concat(anovas, ignore_index=True),
        "S06_residuals_influence": pd.DataFrame(resid),
        "T01_model_coefficients": pd.concat(coefs, ignore_index=True),
        "T17_RSM_model_summary": quality[["Technology", "Response", "Model terms", "Residual df",
                                          "R2", "R2 adj", "R2 pred", "s", "p model",
                                          "p lack of fit"]].copy(),
    }


def design_and_domain(designs):
    """T02: executed levels, coding and Omega."""
    constraints = {("HWE", "x1"): "Omega = executed axial range",
                   ("HWE", "x2"): "Omega restricted to the factorial range",
                   ("HWE", "x3"): "Omega = executed axial range",
                   ("USAE", "x1"): "Omega = executed axial range",
                   ("USAE", "x2"): "Omega = executed range; amplitude limited to 60 % in this study"}
    rows = []
    for tech in S.TECHNOLOGIES:
        data = designs[tech]
        lim = C.coded_to_real(tech, C.domain_bounds(tech).T)
        for j, x in enumerate(S.factors(tech)):
            column, centre, step = S.CODING[tech][x]
            axial = data[(data["point_type"] == "axial") & (data[x].abs() > 1e-6)]
            rows.append({
                "Technology": tech, "Factor": S.FACTOR_NAMES[tech][x],
                "Unit": S.FACTOR_UNITS[tech][x], "Coded variable": x, "Centre": centre,
                "Step (1 coded unit)": step,
                "Factorial levels": f"{centre - step:g} / {centre + step:g}",
                "Executed axial levels": " / ".join(f"{v:g}" for v in sorted(axial[column])),
                "Executed axial levels (coded)": " / ".join(f"{v:+.2f}" for v in sorted(axial[x])),
                "Omega lower": float(lim[0, j]), "Omega upper": float(lim[1, j]),
                "Domain constraint": constraints[(tech, x)]})
        counts = data["point_type"].value_counts()
        runs = (f"{counts.get('factorial', 0)} factorial, {counts.get('axial', 0)} axial, "
                f"{counts.get('central', 0)} centre")
        real_cols = [S.CODING[tech][x][0] for x in S.factors(tech)]
        groups = data.groupby(real_cols + ["point_type"]).size().reset_index(name="n")
        fac = groups[groups["point_type"] == "factorial"]
        if len(fac) and int(fac["n"].sum()) > len(fac) and fac["n"].nunique() == 1:
            rep = int(fac["n"].iloc[0])
            word = {2: "in duplicate", 3: "in triplicate"}.get(rep, f"with {rep} replicates")
            sup = {2: "²", 3: "³"}.get(S.n_factors(tech), f"^{S.n_factors(tech)}")
            outer = groups[groups["point_type"] == "axial"]
            single = int((outer["n"] == 1).sum())
            parts = [f"2{sup} factorial {word}", f"{counts.get('central', 0)} centre"]
            parts.append(f"{single} single outer points" if single == len(outer)
                         else f"{int(outer['n'].sum())} outer runs at {len(outer)} conditions")
            runs = f"{len(data)} extractions at {len(groups)} conditions (" + ", ".join(parts) + ")"
        for row in rows[-S.n_factors(tech):]:
            row["Runs"] = runs
    return pd.DataFrame(rows)


def refit_without_USAE13(designs, models):
    """S28: USAE models without run USAE-13 (same terms and re-selected) and equal-weight optimum."""
    data = designs["USAE"]
    reduced = data[data["sample_code"] != "USAE-13"].reset_index(drop=True)
    rows, same = [], {}
    for response in S.RESPONSES:
        full = models[("USAE", response)]
        refit = C.fit_model(reduced, response, full["terms"], "USAE")
        same[("USAE", response)] = refit
        reselected = C.select_model(reduced, response, "USAE")
        for k, name in enumerate(["Intercept"] + list(full["terms"])):
            rows.append({"Response": response, "Quantity": f"coefficient {name}",
                         "All runs": float(full["beta"][k]),
                         "Without USAE-13 (same terms)": float(refit["beta"][k]),
                         "Without USAE-13 (re-selected)": np.nan})
        for label, key in (("R2", "R2"), ("p lack of fit", "p_LOF")):
            rows.append({"Response": response, "Quantity": label, "All runs": float(full[key]),
                         "Without USAE-13 (same terms)": float(refit[key]),
                         "Without USAE-13 (re-selected)": float(reselected[key])})
        rows.append({"Response": response, "Quantity": "model terms",
                     "All runs": ", ".join(full["terms"]),
                     "Without USAE-13 (same terms)": ", ".join(refit["terms"]),
                     "Without USAE-13 (re-selected)": ", ".join(reselected["terms"])})
    all_runs = {k: v for k, v in models.items() if k[0] == "USAE"}
    for label, model_set in (("All runs", all_runs), ("Without USAE-13 (same terms)", same)):
        opt = C.continuous_optimum(model_set, "USAE", S.SCENARIOS["1:1:1"])
        for j, x in enumerate(S.factors("USAE")):
            rows.append({"Response": "-", "Quantity": "continuous 1:1:1 optimum, "
                         f"{S.factor_column('USAE', x)}", label: float(opt["real"][j])})
        rows.append({"Response": "-", "Quantity": "continuous 1:1:1 optimum, D",
                     label: float(opt["D"])})
    table = pd.DataFrame(rows)
    return table.groupby(["Response", "Quantity"], sort=False, as_index=False).first()


def reference_models_HWE(designs):
    """Earlier HWE specification refitted to the present data."""
    return {("HWE", r): C.fit_model(designs["HWE"], r, S.REFERENCE_TERMS_HWE[r], "HWE")
            for r in S.RESPONSES}


def domain_sensitivity_HWE(models, reference):
    """S20: equal-weight continuous optimum with the HWE ratio restricted to 40-60 or 33-66 mL/g."""
    rows = []
    for set_label, model_set in (("Final models", models),
                                 ("Reference specification (refitted)", reference)):
        for dom_label, released in (("Omega (ratio constrained to +-1)", False),
                                    ("Sensitivity (ratio released to the axial range)", True)):
            opt = C.continuous_optimum(model_set, "HWE", S.SCENARIOS["1:1:1"],
                                       ratio_sensitivity=released)
            rows.append({"Model set": set_label, "Domain": dom_label,
                         "Temperature (C)": float(opt["real"][0]),
                         "Water:seed ratio (mL/g)": float(opt["real"][1]),
                         "pH": float(opt["real"][2]), "YR (%)": float(opt["Y"][0] * 100.0),
                         "WAC (g/g)": float(opt["Y"][1]), "SOL (%)": float(opt["Y"][2]),
                         "D (within technology)": float(opt["D"])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# Sensitivity to the model specification (Table S3, Fig. S1)
# ------------------------------------------------------------------------------------------------
FINAL = "Final (hierarchical)"
REFERENCE = "Reference (earlier analysis, HWE)"


def specification_sets(designs, models, reference):
    """Final, full quadratic, earlier HWE specification and PRESS-guided model sets."""
    full, press = {}, {}
    for tech in S.TECHNOLOGIES:
        for r in S.RESPONSES:
            full[(tech, r)] = C.fit_model(designs[tech], r, S.full_quadratic_terms(tech), tech)
            press[(tech, r)] = C.select_model_press(designs[tech], r, tech)
    return {FINAL: models, "Full quadratic": full, REFERENCE: reference, "PRESS-guided": press}


def specification_summary(models, tech, grid, W):
    """Non-dominated grid set, its PC1 share, equal-weight optimum and preference-map choices."""
    F = -C.predict_responses(models, tech, grid)
    idx = pareto.non_dominated(F)
    X_nd, Y_nd = grid[idx], -F[idx]
    lim = C.domain_bounds(tech)
    centred = (X_nd - lim[:, 0]) / (lim[:, 1] - lim[:, 0])
    centred = centred - centred.mean(axis=0)
    if len(X_nd) > 2 and float((centred ** 2).sum()) > 0:
        _, sv, _ = np.linalg.svd(centred, full_matrices=False)
        pc1 = float((sv ** 2)[0] / (sv ** 2).sum())
    else:
        pc1 = 1.0
    optimum = C.continuous_optimum(models, tech, S.SCENARIOS["1:1:1"])
    choices = np.empty((len(W), grid.shape[1]))
    for i, w in enumerate(W):
        choices[i] = X_nd[int(np.argmax(C.desirability_at(models, tech, X_nd, w)[2]))]
    return {"X_nd": X_nd, "Y_nd": Y_nd, "R_nd": C.coded_to_real(tech, X_nd), "pc1": pc1,
            "optimum": optimum, "choices": choices, "n_nd": int(len(X_nd))}


def specification_sensitivity(designs, models, reference):
    """S22 and S23, plus the summaries used for Fig. S1."""
    sets = specification_sets(designs, models, reference)
    W = C.simplex_grid(S.SIMPLEX_STEP_SENSITIVITY)
    rows, comparisons, summaries = [], [], {}
    for tech in S.TECHNOLOGIES:
        grid = C.regular_grid(tech, S.n_grid(S.N_SPECIFICATION, tech))
        lim = C.domain_bounds(tech)
        widths = C.domain_widths(tech)
        labels = [k for k in sets if not (tech == "USAE" and k == REFERENCE)]
        for label in labels:
            ms = sets[label]
            summary = specification_summary(ms, tech, grid, W)
            summaries[(tech, label)] = summary
            row = {"Technology": tech, "Specification": label,
                   "Meets the classical acceptance requirements": all(
                       C.meets_requirements(ms[(tech, r)])[0] for r in S.RESPONSES),
                   "Non-significant terms retained (three responses)": sum(
                       1 for r in S.RESPONSES for t in ms[(tech, r)]["terms"]
                       if float(ms[(tech, r)]["result"].pvalues[C.statsmodels_name(t)]) > S.ALPHA),
                   "Terms per response": " | ".join(
                       f"{r}: {', '.join(ms[(tech, r)]['terms'])}" for r in S.RESPONSES),
                   "Non-dominated grid points": summary["n_nd"],
                   "PC1 variance share of the front": summary["pc1"]}
            for j, x in enumerate(S.factors(tech)):
                name = S.FACTOR_NAMES[tech][x]
                row[f"{name} range on the front{S.unit_suffix(tech, x)}"] = float(
                    np.ptp(summary["R_nd"][:, j]))
                row[f"Equal-weight {name.lower()}{S.unit_suffix(tech, x)}"] = float(
                    summary["optimum"]["real"][j])
            for j, r in enumerate(S.RESPONSES):
                row[f"Equal-weight {r} ({S.RESPONSE_UNITS[r]})"] = float(
                    summary["optimum"]["Y"][j] * S.PRESENTATION_FACTOR[r])
            row["Equal-weight D (within technology)"] = float(summary["optimum"]["D"])
            rows.append(row)
        base = summaries[(tech, FINAL)]
        for label in labels[1:]:
            other = summaries[(tech, label)]
            d_factors = [abs(other["optimum"]["real"][j] - base["optimum"]["real"][j]) / widths[j]
                         for j in range(len(widths))]
            d_resp = {r: abs(other["optimum"]["Y"][j] - base["optimum"]["Y"][j]) * S.PRESENTATION_FACTOR[r]
                      for j, r in enumerate(S.RESPONSES)}
            d_map = np.max(np.abs(other["choices"] - base["choices"]) / (lim[:, 1] - lim[:, 0]), axis=1)
            material = (max(d_factors) > S.MATERIAL_FACTOR or
                        any(d_resp[r] > S.MATERIAL_RESPONSE[r] for r in S.RESPONSES) or
                        (base["pc1"] >= 0.99) != (other["pc1"] >= 0.99) or
                        float(np.mean(d_map > S.MATERIAL_FACTOR)) > 0.10)
            comp = {"Technology": tech, "Specification": label, "Compared with": FINAL,
                    "Max shift of the equal-weight condition (fraction of domain width)":
                        float(max(d_factors)),
                    "Front is one-dimensional (PC1 >= 0.99)": bool(other["pc1"] >= 0.99),
                    "Front is one-dimensional in the final specification": bool(base["pc1"] >= 0.99),
                    "Preference-map nodes shifting more than the materiality threshold (%)":
                        100.0 * float(np.mean(d_map > S.MATERIAL_FACTOR)),
                    "Median preference-map shift (fraction of domain width)": float(np.median(d_map)),
                    "Materially different": bool(material)}
            for r in S.RESPONSES:
                comp[f"Equal-weight shift in {r} ({S.RESPONSE_UNITS[r]})"] = d_resp[r]
            comparisons.append(comp)
    return pd.DataFrame(rows), pd.DataFrame(comparisons), summaries
