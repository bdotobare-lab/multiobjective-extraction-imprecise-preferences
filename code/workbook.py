"""Write the result tables as CSV files and assemble Supplementary_Data.xlsx."""
from decimal import Decimal

import pandas as pd

import core as C

RAW_NOTE = "Raw data of the experimental design, as recorded (values unaltered)"
RESULT_NOTE = "Output of code/run_analysis.py"

# (sheet, "Used in") in workbook order; every result sheet is the CSV of the same name
RESULT_SHEETS = [
    ("S02_model_selection_trace", "3.1"), ("S03_final_model_quality", "Table S2"),
    ("S04_final_model_ANOVA", "Table 2; Table S2"), ("S06_residuals_influence", None),
    ("S08_Pareto_front_HWE", None), ("S08_Pareto_front_USAE", None),
    ("S09_front_vs_continuous", None), ("S09_front_dimensionality", None),
    ("S11_preference_map_HWE", None), ("S11_preference_map_USAE", None),
    ("S13_scenarios_vs_map", None), ("S15_operating_region_points", None),
    ("S20_domain_sensitivity_HWE", "Table S3"), ("S22_specification_sensitivity", "Table S3"),
    ("S23_materiality", "Table S3"), ("S26_acceptability_cells", "Table S4"),
    ("S27_Monte_Carlo_convergence", "Table S4"), ("S28_refit_without_USAE-13", "Table S3"),
    ("S30_limit_sensitivity", "Table S8"), ("T01_model_coefficients", "Table S1"),
    ("T02_design_and_domain", None), ("T03_individual_optima", None),
    ("T04_preference_scenarios", None), ("T05_recommended_condition", "3.2"),
    ("T06_physical_comparison", None), ("T07_front_relevance", None),
    ("T08_relevance_summary", "Table S5"), ("T09_operating_region", "Table S6"),
    ("T10_validation_descriptive", None), ("T12_validation_Welch", "Table S7"),
    ("T14_observed_vs_predicted", "3.4"), ("T15_acceptability_summary", "Table S4"),
    ("T16_validation_vs_PI", "3.4"), ("T17_RSM_model_summary", None),
]

VARIABLES = [
    ("YR", "%", "Extraction yield: mass of freeze-dried mucilage / mass of seeds used × 100 (Section 2.2)."),
    ("WAC", "g/g", "Water absorption capacity: (mass of hydrated sample − initial mass) / initial mass (Section 2.2)."),
    ("SOL", "%", "Water solubility: solubilised solids / initial dry mass × 100 (Section 2.2)."),
    ("Temperature", "°C", "HWE extraction temperature; coded x1 = (T − 75)/5."),
    ("Water:seed ratio", "mL/g", "HWE volume of water per gram of seed; coded x2 = (ratio − 50)/10."),
    ("pH", "–", "HWE extraction pH; coded x3 = pH − 8."),
    ("Sonication time", "min", "USAE sonication time set on the processor timer, which counts only the "
                               "pulse-on time (Section 2.2); coded x1 = (t − 30)/10."),
    ("Amplitude", "%", "USAE amplitude set on the processor; coded x2 = (A − 50)/10; limited to 60 % in this study."),
    ("Run index", "–", "Position of the run in the design table; not the execution order (runs were "
                       "executed in random order)."),
    ("Sample code", "–", "Sample identifier: technology and run index of the design (HWE-01 to HWE-18, "
                         "USAE-01 to USAE-18) or replicate number of the confirmation extractions "
                         "(HWE-OPT-1 to HWE-OPT-3, USAE-OPT-1 to USAE-OPT-6)."),
    ("HWE-OPT / USAE-OPT", "–", "Equal-weight recommendations of the framework (Table 3), extracted in "
                                "independent replicates for the experimental validation (HWE-OPT, n = 3; "
                                "USAE-OPT, n = 6; Section 2.7)."),
]


def percent(fraction):
    """Fraction -> % by moving the decimal point of the recorded value (no binary rounding)."""
    return float(Decimal(repr(float(fraction))) * 100)


def data_sheets():
    hwe = pd.read_csv(C.DATA_DIR / "design_HWE.csv", float_precision="round_trip")
    usae = pd.read_csv(C.DATA_DIR / "design_USAE.csv", float_precision="round_trip")
    val = pd.read_csv(C.DATA_DIR / "validation.csv", float_precision="round_trip")
    design_hwe = pd.DataFrame({
        "Run index": hwe["run_index"], "Sample code": hwe["sample_code"],
        "Temperature (°C)": hwe["temperature_C"], "Water:seed ratio (mL/g)": hwe["water_seed_ratio_mL_g"],
        "pH": hwe["pH"], "YR (%)": hwe["YR_fraction"].map(percent), "WAC (g/g)": hwe["WAC_g_g"],
        "SOL (%)": hwe["SOL_pct"]})
    design_usae = pd.DataFrame({
        "Run index": usae["run_index"], "Sample code": usae["sample_code"],
        "Sonication time (min)": usae["sonication_time_min"], "Amplitude (%)": usae["amplitude_pct"],
        "YR (%)": usae["YR_fraction"].map(percent), "WAC (g/g)": usae["WAC_g_g"], "SOL (%)": usae["SOL_pct"]})
    validation = pd.DataFrame({
        "Treatment": val["treatment"], "Sample code": val["sample_code"],
        "YR (%)": val["YR_fraction"].map(percent), "WAC (g/g)": val["WAC_g_g"], "SOL (%)": val["SOL_pct"]})
    return {"Data_design_HWE": design_hwe, "Data_design_USAE": design_usae, "Data_validation": validation}


def write_outputs(tables, table_dir, workbook_path):
    """One CSV per result table, then the workbook (each sheet read back from its CSV)."""
    for name, df in tables.items():
        df.to_csv(table_dir / f"{name}.csv", index=False, encoding="utf-8")
    results = {name: pd.read_csv(table_dir / f"{name}.csv") for name, _ in RESULT_SHEETS}
    data = data_sheets()
    index = [("Variables", "Units, definitions and treatment codes", len(VARIABLES), None)]
    index += [(k, RAW_NOTE, len(v), "2.2; 2.3; 2.7") for k, v in data.items()]
    index[-1] = ("Data_validation", "Experimental response values analysed in the article for the "
                 "HWE-OPT (n = 3) and USAE-OPT (n = 6) confirmation extractions.",
                 len(data["Data_validation"]), "2.2; 2.3; 2.7")
    index += [(name, RESULT_NOTE, len(results[name]), used) for name, used in RESULT_SHEETS]
    with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
        pd.DataFrame(index, columns=["Sheet", "Content", "Rows", "Used in"]).to_excel(
            writer, sheet_name="Index", index=False)
        pd.DataFrame(VARIABLES, columns=["Variable or code", "Unit", "Definition"]).to_excel(
            writer, sheet_name="Variables", index=False)
        for name, df in {**data, **results}.items():
            df.to_excel(writer, sheet_name=name, index=False)
