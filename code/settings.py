"""Fixed settings of the analysis: factors and coding, optimisation domain, desirability limits,
weight scenarios, grids, algorithm parameters and seeds (Sections 2.3-2.6, Supplementary Note S1)."""
import itertools

TECHNOLOGIES = ("HWE", "USAE")
RESPONSES = ("YR", "WAC", "SOL")          # YR is handled as a fraction internally, reported in %
RESPONSE_UNITS = {"YR": "%", "WAC": "g/g", "SOL": "%"}
PRESENTATION_FACTOR = {"YR": 100.0, "WAC": 1.0, "SOL": 1.0}
RESPONSE_LABELS = {"YR": "Extraction yield (%)", "WAC": "Water absorption capacity (g/g)",
                   "SOL": "Water solubility (%)"}

# Factors and coding: x = (value - centre) / step
FACTORS = {"HWE": ("x1", "x2", "x3"), "USAE": ("x1", "x2")}
CODING = {
    "HWE": {"x1": ("temperature_C", 75.0, 5.0), "x2": ("water_seed_ratio_mL_g", 50.0, 10.0),
            "x3": ("pH", 8.0, 1.0)},
    "USAE": {"x1": ("sonication_time_min", 30.0, 10.0), "x2": ("amplitude_pct", 50.0, 10.0)},
}
FACTOR_NAMES = {"HWE": {"x1": "Temperature", "x2": "Water:seed ratio", "x3": "pH"},
                "USAE": {"x1": "Sonication time", "x2": "Amplitude"}}
FACTOR_UNITS = {"HWE": {"x1": "C", "x2": "mL/g", "x3": "-"}, "USAE": {"x1": "min", "x2": "%"}}
FACTOR_UNITS_FIG = {"HWE": {"x1": "°C", "x2": "mL/g", "x3": "-"}, "USAE": {"x1": "min", "x2": "%"}}
FACTOR_LABELS = {"HWE": {"x1": "Temperature (°C)", "x2": "Water:seed ratio (mL/g)", "x3": "pH"},
                 "USAE": {"x1": "Sonication time (min)", "x2": "Amplitude (%)"}}

# Optimisation domain Omega (coded): executed outer levels, HWE ratio restricted to its factorial
# range, USAE amplitude limited to 60 %.
DOMAIN = {"HWE": {"x1": (-1.8, 1.6), "x2": (-1.0, 1.0), "x3": (-1.7, 1.7)},
          "USAE": {"x1": (-1.7, 1.7), "x2": (-1.7, 1.0)}}
DOMAIN_RATIO_SENSITIVITY_HWE = {"x1": (-1.8, 1.6), "x2": (-1.7, 1.6), "x3": (-1.7, 1.7)}

# Desirability (larger-is-better, linear exponent); YR limits as fractions
DESIRABILITY_EXPONENT = 1.0
DESIRABILITY_LIMITS = {
    "HWE": {"YR": (0.18, 0.24), "WAC": (30.0, 44.0), "SOL": (70.0, 100.0)},
    "USAE": {"YR": (0.18, 0.24), "WAC": (25.0, 35.0), "SOL": (95.0, 100.0)},
}
SCENARIOS = {"1:1:1": (1.0, 1.0, 1.0), "3:1:1": (3.0, 1.0, 1.0),
             "1:3:1": (1.0, 3.0, 1.0), "1:1:3": (1.0, 1.0, 3.0)}
# One limit changed at a time (response, 0 = lower / 1 = upper, change), Table S8
LIMIT_SENSITIVITY_CASES = {
    "HWE": [("WAC", 1, -4.0), ("WAC", 1, +4.0), ("WAC", 0, -4.0), ("WAC", 0, +4.0),
            ("YR", 1, -0.02), ("YR", 1, +0.02), ("SOL", 0, -10.0), ("SOL", 0, +10.0)],
    "USAE": [("WAC", 1, -4.0), ("WAC", 1, +4.0), ("WAC", 0, -4.0), ("WAC", 0, +4.0),
             ("YR", 1, -0.02), ("YR", 1, +0.02), ("SOL", 0, -5.0), ("SOL", 0, +2.0)],
}

# Preference acceptability (SMAA on the weights only)
N_SMAA = 20_000
SMAA_SEED = 20260925
SMAA_DISTRIBUTIONS = {"Dirichlet(1,1,1) - uniform": (1.0, 1.0, 1.0),
                      "Dirichlet(5,5,5) - moderately centred": (5.0, 5.0, 5.0),
                      "Dirichlet(20,20,20) - strongly centred": (20.0, 20.0, 20.0)}
MAIN_SMAA_DISTRIBUTION = "Dirichlet(1,1,1) - uniform"
SMAA_CONVERGENCE_POINTS = (5_000, 10_000, 20_000)
CELL_WIDTHS = {"HWE": {"x1": 1.0, "x2": 5.0, "x3": 0.5}, "USAE": {"x1": 2.0, "x2": 1.0}}

# Grids (points per axis for three factors; two-factor grids keep the same total, see n_grid)
SIMPLEX_STEP = 30              # 496 weight vectors
SIMPLEX_STEP_SENSITIVITY = 9   # 55 weight vectors (model-specification sensitivity)
N_DENSE = 41                   # external dominance check of the front
N_SPECIFICATION = 33           # non-dominated grid sets under alternative specifications
N_REGION = 31                  # operating region
N_CONTOUR = 121                # surfaces

# NSGA-II
SEED = 20260827                # differential evolution and global numpy seed
NSGA_POPULATION = 200
NSGA_GENERATIONS = 300
NSGA_SEEDS = (20260827, 20260828, 20260829)

# Inference and operating region
ALPHA = 0.05
JOINT_COVERAGE = "sidak"
MAX_LOSS = 0.10
LOSSES = (0.05, 0.10, 0.15)

# Model-specification sensitivity (Table S3): materiality thresholds
MATERIAL_FACTOR = 0.05                                    # fraction of the domain width
MATERIAL_RESPONSE = {"YR": 0.5, "WAC": 1.0, "SOL": 0.5}   # presentation units
# HWE specification of the earlier analysis, refitted to the present data
REFERENCE_TERMS_HWE = {"YR": ["x1", "x3"],
                       "WAC": ["x1", "x2", "x3", "x1^2", "x2^2", "x3^2", "x1x2", "x1x3", "x2x3"],
                       "SOL": ["x1", "x2", "x3", "x1^2", "x2^2", "x3^2", "x1x2", "x1x3", "x2x3"]}

# Validation treatments (equal-weight recommendations)
VALIDATION_TREATMENTS = ["HWE-OPT", "USAE-OPT"]


def factors(tech):
    return FACTORS[tech]


def n_factors(tech):
    return len(FACTORS[tech])


def n_grid(n_per_axis_3d, tech):
    """Points per axis: the declared value for three factors, n^(3/2) for two factors."""
    k = n_factors(tech)
    return int(n_per_axis_3d) if k == 3 else int(round(n_per_axis_3d ** (3.0 / k)))


def full_quadratic_terms(tech):
    f = factors(tech)
    return list(f) + [f"{x}^2" for x in f] + [f"{a}{b}" for a, b in itertools.combinations(f, 2)]


def unit_suffix(tech, x):
    """' (unit)' for a column header; empty for pH."""
    u = FACTOR_UNITS[tech][x]
    return "" if u.strip() in ("-", "") else f" ({u})"


def unit_text(tech, x, figure=False):
    """' unit' for running text; empty for pH."""
    u = (FACTOR_UNITS_FIG if figure else FACTOR_UNITS)[tech][x]
    return "" if u.strip() in ("-", "") else f" {u}"


def factor_column(tech, x):
    return f"{FACTOR_NAMES[tech][x]}{unit_suffix(tech, x)}"


def response_column(r):
    return f"{r} ({RESPONSE_UNITS[r]})"
