"""Reproduce every table and figure of the article and its supplement from the raw data.

    python code/run_analysis.py [--output DIR] [--skip-s9]

Writes DIR/tables/*.csv (including Table S9), DIR/Supplementary_Data.xlsx and DIR/figures/
(Figures 1-7, S1-S3); default DIR: ./output. --skip-s9 omits the slow coefficient-uncertainty
propagation (Table S9, about 17 min).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import settings as S
import core as C
import models as M
import pareto as P
import preferences as PR
import robustness as R
import validation as V
import figures as F
import workbook
import figure1_framework
import coefficient_uncertainty

HERE = Path(__file__).resolve().parent


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", default=str(HERE.parent / "output"))
    ap.add_argument("--skip-s9", action="store_true", help="skip Table S9 (coefficient uncertainty)")
    args = ap.parse_args(argv)
    out = Path(args.output)
    tab_dir, fig_dir = out / "tables", out / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def step(text):
        print(f"[{time.time() - t0:6.0f} s] {text}", flush=True)

    F.configure_style()
    np.random.seed(S.SEED)
    T = {}

    step("Response surface models (Tables 1-2, S1-S2)")
    designs = {t: C.load_design(t) for t in S.TECHNOLOGIES}
    validation = C.load_validation()
    models = M.final_models(designs)
    T.update(M.model_tables(models, designs))
    T["T02_design_and_domain"] = M.design_and_domain(designs)
    T["HWE_design_sum_x4"] = M.design_sum_x4(designs)        # quoted in Section 2.3 only
    T["S28_refit_without_USAE-13"] = M.refit_without_USAE13(designs, models)
    T["T03_individual_optima"] = P.individual_optima(models)

    step("Pareto fronts (NSGA-II, refinement, dominance checks)")
    fronts = {t: P.build_front(models, t) for t in S.TECHNOLOGIES}
    for t in S.TECHNOLOGIES:
        T[f"S08_Pareto_front_{t}"] = P.front_table(fronts[t])
    T["S09_front_dimensionality"] = pd.DataFrame([P.front_dimensionality(fronts[t])
                                                  for t in S.TECHNOLOGIES])

    step("Preference scenarios (Table 3)")
    T["T04_preference_scenarios"], T["T05_recommended_condition"], T["S09_front_vs_continuous"] = \
        P.scenarios(models, fronts)
    recommended = {t: C.select_on_front(fronts[t], models, S.SCENARIOS["1:1:1"]) for t in S.TECHNOLOGIES}
    T["T06_physical_comparison"] = P.physical_comparison(T["T04_preference_scenarios"])
    reference = M.reference_models_HWE(designs)
    T["S20_domain_sensitivity_HWE"] = M.domain_sensitivity_HWE(models, reference)

    step("Preference map and acceptability (Table S4)")
    pmap = PR.preference_map(models, fronts)
    for t in S.TECHNOLOGIES:
        T[f"S11_preference_map_{t}"] = pmap[t]["table"]
    T["S13_scenarios_vs_map"] = PR.scenarios_vs_map(models, fronts, pmap)
    T["S26_acceptability_cells"], T["T15_acceptability_summary"], T["S27_Monte_Carlo_convergence"] = \
        PR.smaa(fronts)
    step("Sensitivity to the desirability limits (Table S8)")
    T["S30_limit_sensitivity"] = PR.limit_sensitivity(models, fronts)

    step("Distinguishability and operating region (Tables S5-S6)")
    T["T07_front_relevance"], T["T08_relevance_summary"] = R.relevance(models, fronts, validation, recommended)
    F.fig_front_differences(models, T["T07_front_relevance"], fig_dir, "Figure_S2_front_differences")
    regions, T["T09_operating_region"], T["S15_operating_region_points"] = R.operating_regions(models, recommended)
    F.fig_region_slices(regions["HWE"], recommended, "HWE", fig_dir, "Figure_S3_operating_region_HWE")

    step("Sensitivity to the model specification (Table S3)")
    T["S22_specification_sensitivity"], T["S23_materiality"], summaries = \
        M.specification_sensitivity(designs, models, reference)
    F.fig_specification(summaries, fig_dir, "Figure_S1_model_specification")

    step("Experimental validation (Tables 4, S7)")
    T["T10_validation_descriptive"] = V.descriptive(validation)
    T["T12_validation_Welch"] = V.welch_table(validation)
    T["T14_observed_vs_predicted"], T["T16_validation_vs_PI"] = \
        V.observed_vs_predicted(models, validation, recommended, designs)

    step("Figures 2-7")
    F.fig_surfaces(models, designs, fig_dir, "Figure_2_response_surfaces")
    F.fig_fronts(fronts, recommended, fig_dir, "Figure_3_pareto_fronts")
    F.fig_preference_maps(pmap, fig_dir, "Figure_4_preference_maps")
    F.fig_acceptability(T["S26_acceptability_cells"], fig_dir, "Figure_5_acceptability")
    F.fig_relevance_region(models, recommended, designs, T["T08_relevance_summary"], regions,
                           fig_dir, "Figure_6_relevance_operating_region")
    F.fig_validation(validation, T["T10_validation_descriptive"], T["T12_validation_Welch"],
                     fig_dir, "Figure_7_validation")

    step("Tables and Supplementary_Data.xlsx")
    workbook.write_outputs(T, tab_dir, out / "Supplementary_Data.xlsx")

    step("Figure 1")
    figure1_framework.draw(fig_dir)
    if not args.skip_s9:
        step("Table S9 (coefficient uncertainty)")
        coefficient_uncertainty.run(designs, models, tab_dir)
    step(f"Done. Results in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
