# Data

These files contain the experimental response values used in the manuscript and correspond to the
data sheets in `Supplementary_Data.xlsx`. Extraction yield is stored as a fraction in the CSV files
and is converted to a percentage in the analysis outputs.

| File | Content |
|---|---|
| `design_HWE.csv` | Hot-water extraction, three-factor central composite design, 18 runs |
| `design_USAE.csv` | Ultrasound-assisted extraction, 18 extractions at nine conditions |
| `validation.csv` | Confirmation extractions at the equal-weight recommendations: HWE-OPT (n = 3) and USAE-OPT (n = 6) |

## Columns

| Column | Unit | Description |
|---|---|---|
| `run_index` | – | Position of the run in the design table; not the execution order (runs were executed in random order) |
| `sample_code` | – | Sample identifier: technology and run index in the design files (HWE-01 to HWE-18, USAE-01 to USAE-18), or treatment and replicate number in `validation.csv` (HWE-OPT-1 to HWE-OPT-3, USAE-OPT-1 to USAE-OPT-6) |
| `temperature_C` | °C | HWE extraction temperature; coded x1 = (T − 75)/5 |
| `water_seed_ratio_mL_g` | mL/g | HWE volume of water per gram of seed; coded x2 = (ratio − 50)/10 |
| `pH` | – | HWE extraction pH; coded x3 = pH − 8 |
| `sonication_time_min` | min | USAE sonication time set on the processor timer (pulse-on time only); coded x1 = (t − 30)/10 |
| `amplitude_pct` | % | USAE amplitude; coded x2 = (A − 50)/10 |
| `YR_fraction` | g/g | Extraction yield: mass of freeze-dried mucilage / mass of seeds |
| `WAC_g_g` | g/g | Water absorption capacity |
| `SOL_pct` | % | Water solubility |
| `treatment` | – | HWE-OPT or USAE-OPT |

The HWE outer (axial) runs are recorded at the levels actually executed (66/83 °C, 33/66 mL/g,
pH 6.3/9.7). Each design run was measured once per response. The validation extractions were run at
83 °C, 60 mL/g and pH 6.4 (HWE-OPT; recommended pH 6.39) and at 47 min and 60 % amplitude
(USAE-OPT); model predictions are evaluated at the recommended conditions computed by the code.
