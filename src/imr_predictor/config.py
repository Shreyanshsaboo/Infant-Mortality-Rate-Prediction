"""Configuration, canonical indicator lists, state mappings, and policy lever definitions."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATA_REF_DIR = PROJECT_ROOT / "data" / "reference"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
METRICS_DIR = OUTPUTS_DIR / "metrics"
FIGURES_DIR = OUTPUTS_DIR / "figures"

RAW_STATE_CSV = DATA_RAW_DIR / "nfhs_full.csv"
RAW_DISTRICT_CSV = DATA_RAW_DIR / "all_india_nfhs6_district.csv"
RAW_GEOJSON = DATA_RAW_DIR / "india_states.geojson"
SRS_REFERENCE_CSV = DATA_REF_DIR / "srs_imr_reference.csv"
SRS_PANEL_CSV = DATA_REF_DIR / "srs_panel_2015_2024.csv"
SRS_HISTORICAL_CSV = DATA_REF_DIR / "srs_historical_1971_2024.csv"
OWID_IGME_CSV = DATA_REF_DIR / "owid_un_igme_imr.csv"

PROCESSED_STATE_CSV = DATA_PROCESSED_DIR / "state_panel_nfhs3_to_6.csv"
PROCESSED_STATE_PARQUET = DATA_PROCESSED_DIR / "state_panel_nfhs3_to_6.parquet"
PROCESSED_DISTRICT_NFHS6_CSV = DATA_PROCESSED_DIR / "district_nfhs6_wide.csv"
PROCESSED_DISTRICT_NFHS5_CSV = DATA_PROCESSED_DIR / "district_nfhs5_wide.csv"
PROCESSED_FUSION_CSV = DATA_PROCESSED_DIR / "multisource_fusion_panel_2018_2025.csv"
PROCESSED_UNIFIED_PANEL_CSV = DATA_PROCESSED_DIR / "unified_canonical_panel_2015_2050.csv"
UNIFIED_MODEL_PATH = MODELS_DIR / "unified_imr_model.joblib"

MIN_SUPPORTED_YEAR = 1971
NFHS4_START_YEAR = 2015
MAX_SUPPORTED_YEAR = 2050  # Full 80-year historical (1971-2024) + forecast (2025-2050) horizon

TARGET_IMR = "Infant mortality rate (per 1000)"
TARGET_U5MR = "Under-five mortality rate (per 1000)"

ROUND_YEAR_MAP: dict[str, float] = {
    "NFHS-3": 2005.5,
    "NFHS-4": 2015.5,
    "NFHS-5": 2020.0,
    "NFHS-6": 2023.5,
}

# 56 shift-free harmonized non-mortality indicators across NFHS-4, NFHS-5, and NFHS-6
STATE_BASE_FEATURES: list[str] = [
    "ANC visit in first trimester (%)",
    "ANC: 4+ visits (%)",
    "Births delivered by caesarean section (%)",
    "Breastfed child 6-23m adequate diet (%)",
    "C-section in private facility (%)",
    "C-section in public facility (%)",
    "Child 6-8m solid/semi-solid + breastmilk (%)",
    "Child <6m exclusively breastfed (%)",
    "Child ARI/fever taken to facility (%)",
    "Child breastfed within 1 hour of birth (%)",
    "Child received 3 doses polio (%)",
    "Child received BCG (%)",
    "Child received measles/MCV 1st dose (%)",
    "Child received vitamin A dose (%)",
    "Children under 5 severely wasted (%)",
    "Children under 5 stunted (%)",
    "Children under 5 underweight (%)",
    "Children under 5 wasted (%)",
    "Ever-married women experienced spousal violence (%)",
    "FP: Any modern method (%)",
    "FP: Female sterilization (%)",
    "FP: Male sterilization (%)",
    "Female population age 6+ who ever attended school (%)",
    "HH member covered by health insurance/scheme (%)",
    "Households using iodized salt (%)",
    "Households with electricity (%)",
    "Households with improved drinking-water source (%)",
    "Institutional births (%)",
    "Institutional births in public facility (%)",
    "Last birth protected vs neonatal tetanus (%)",
    "Married women participate in HH decisions (%)",
    "Men 25-29 married before age 21 (%)",
    "Men BMI below normal (%)",
    "Men overweight/obese (%)",
    "Men who consume alcohol (%)",
    "Men who use any tobacco (%)",
    "Mother received MCP card (%)",
    "Mother took IFA 100+ days (%)",
    "PNC for mother within 2 days (%)",
    "Population below age 15 years (%)",
    "Prevalence of ARI symptoms (%)",
    "Prevalence of diarrhoea, last 2 weeks (%)",
    "Total child 6-23m adequate diet (%)",
    "Total fertility rate (children per woman)",
    "Total unmet need for FP (%)",
    "Unmet need for spacing (%)",
    "Women (15-49) with 10+ years schooling (%)",
    "Women 15-19 already mothers/pregnant (%)",
    "Women 15-24 hygienic menstrual protection (%)",
    "Women 20-24 married before age 18 (%)",
    "Women BMI below normal (%)",
    "Women overweight/obese (%)",
    "Women paid in cash for work (%)",
    "Women who consume alcohol (%)",
    "Women who use any tobacco (%)",
    "Women with own mobile phone (%)",
]

ENGINEERED_FEATURES: list[str] = [
    "maternal_care_index",
    "immunization_index",
    "child_undernutrition_index",
    "early_reproductive_risk_index",
    "education_infra_index",
    "women_empowerment_digital_index",
    "adult_undernutrition_index",
    "adult_overweight_index",
    "nutrition_gradient_index",
    "csection_access_index",
]

STRATA_FEATURES: list[str] = ["is_rural", "is_urban"]

STATE_MODEL_FEATURES: list[str] = STATE_BASE_FEATURES + ENGINEERED_FEATURES + STRATA_FEATURES

# Prefix-based matching from normalized district indicator text -> canonical state feature name.
# Using normalized prefixes avoids indicator_no shifts seen in single-district UT factsheets.
DISTRICT_INDICATOR_PREFIXES: list[tuple[str, str]] = [
    ("population below age 15 years", "Population below age 15 years (%)"),
    ("population living in households with electricity", "Households with electricity (%)"),
    (
        "population living in households with an improved drinking-water source",
        "Households with improved drinking-water source (%)",
    ),
    ("households using iodized salt", "Households using iodized salt (%)"),
    (
        "households with any usual member covered under a health insurance",
        "HH member covered by health insurance/scheme (%)",
    ),
    (
        "female population age 6 years and above who ever attended school",
        "Female population age 6+ who ever attended school (%)",
    ),
    ("women with 10 or more years of schooling", "Women (15-49) with 10+ years schooling (%)"),
    ("women age 20-24 years married before age 18", "Women 20-24 married before age 18 (%)"),
    ("men age 25-29 years married before age 21", "Men 25-29 married before age 21 (%)"),
    (
        "women age 15-19 years who were already mothers or pregnant",
        "Women 15-19 already mothers/pregnant (%)",
    ),
    ("any modern method", "FP: Any modern method (%)"),
    ("female sterilization", "FP: Female sterilization (%)"),
    ("male sterilization", "FP: Male sterilization (%)"),
    ("total unmet need", "Total unmet need for FP (%)"),
    ("unmet need for spacing", "Unmet need for spacing (%)"),
    ("mothers who had an antenatal check-up in the first trimester", "ANC visit in first trimester (%)"),
    ("mothers who had at least 4 antenatal care visits", "ANC: 4+ visits (%)"),
    (
        "registered pregnancies for which the mother received a mother and child protection",
        "Mother received MCP card (%)",
    ),
    (
        "mothers whose last birth was protected against neonatal tetanus",
        "Last birth protected vs neonatal tetanus (%)",
    ),
    (
        "mothers who consumed iron folic acid for 100 days or more",
        "Mother took IFA 100+ days (%)",
    ),
    ("institutional births (%)", "Institutional births (%)"),
    ("institutional births in public facility", "Institutional births in public facility (%)"),
    ("births delivered by caesarean section", "Births delivered by caesarean section (%)"),
    ("births in a public health facility that were delivered by caesarean section", "C-section in public facility (%)"),
    ("births in a private health facility that were delivered by caesarean section", "C-section in private facility (%)"),
    ("mothers who received postnatal care from", "PNC for mother within 2 days (%)"),
    ("children age 12-23 months who have received bcg", "Child received BCG (%)"),
    ("children age 12-23 months who have received 3 doses of polio", "Child received 3 doses polio (%)"),
    (
        "children age 12-23 months who have received the first dose of measles",
        "Child received measles/MCV 1st dose (%)",
    ),
    (
        "children age 9-35 months who received a vitamin a dose",
        "Child received vitamin A dose (%)",
    ),
    ("prevalence of diarrhoea in the 2 weeks", "Prevalence of diarrhoea, last 2 weeks (%)"),
    ("prevalence of symptoms of acute respiratory infection", "Prevalence of ARI symptoms (%)"),
    ("children with fever or symptoms of ari in the 2 weeks", "Child ARI/fever taken to facility (%)"),
    ("children under age 3 years breastfed within one hour", "Child breastfed within 1 hour of birth (%)"),
    ("children under 5 years who are stunted", "Children under 5 stunted (%)"),
    ("children under 5 years who are wasted", "Children under 5 wasted (%)"),
    ("children under 5 years who are severely wasted", "Children under 5 severely wasted (%)"),
    ("children under 5 years who are underweight", "Children under 5 underweight (%)"),
    ("women whose body mass index (bmi) is below normal", "Women BMI below normal (%)"),
    ("women who are overweight or obese", "Women overweight/obese (%)"),
    ("women age 15 years and above who use any kind of tobacco", "Women who use any tobacco (%)"),
    ("men age 15 years and above who use any kind of tobacco", "Men who use any tobacco (%)"),
]

# District factsheets omit TFR and several state-only adult modules; keep strictly matched district indicators.
DISTRICT_BASE_FEATURES: list[str] = [canonical for _, canonical in DISTRICT_INDICATOR_PREFIXES]
DISTRICT_MODEL_FEATURES: list[str] = DISTRICT_BASE_FEATURES + ENGINEERED_FEATURES + STRATA_FEATURES

# Map external/district state variants -> canonical nfhs_full.csv state names
STATE_NAME_CANONICAL: dict[str, str] = {
    "Andaman And Nicobar Islands": "Andaman and Nicobar Islands",
    "Andaman & Nicobar Islands": "Andaman and Nicobar Islands",
    "Dadra & Nagar Haveli And Daman & Diu": "Dadra & Nagar Haveli and Daman & Diu",
    "Dadra & Nagar Haveli and Daman & Diu": "Dadra & Nagar Haveli and Daman & Diu",
    "Jammu And Kashmir": "Jammu and Kashmir",
    "Jammu & Kashmir": "Jammu and Kashmir",
    "Nct Of Delhi": "NCT of Delhi",
    "Delhi": "NCT of Delhi",
    "NCT of Delhi": "NCT of Delhi",
}

# Interactive policy levers for the What-If Simulator
POLICY_LEVERS: list[dict[str, object]] = [
    {
        "feature": "ANC: 4+ visits (%)",
        "label": "4+ Antenatal Care (ANC) Visits",
        "unit": "%",
        "min": 10.0,
        "max": 100.0,
        "step": 1.0,
        "domain": "Maternal Care",
    },
    {
        "feature": "ANC visit in first trimester (%)",
        "label": "First-Trimester ANC Checkup",
        "unit": "%",
        "min": 15.0,
        "max": 100.0,
        "step": 1.0,
        "domain": "Maternal Care",
    },
    {
        "feature": "Institutional births (%)",
        "label": "Institutional Deliveries",
        "unit": "%",
        "min": 20.0,
        "max": 100.0,
        "step": 1.0,
        "domain": "Maternal Care",
    },
    {
        "feature": "Mother took IFA 100+ days (%)",
        "label": "Maternal IFA 100+ Days",
        "unit": "%",
        "min": 5.0,
        "max": 100.0,
        "step": 1.0,
        "domain": "Maternal Care",
    },
    {
        "feature": "PNC for mother within 2 days (%)",
        "label": "Postnatal Care Within 2 Days",
        "unit": "%",
        "min": 20.0,
        "max": 100.0,
        "step": 1.0,
        "domain": "Maternal Care",
    },
    {
        "feature": "Child received BCG (%)",
        "label": "Child BCG Vaccination",
        "unit": "%",
        "min": 40.0,
        "max": 100.0,
        "step": 1.0,
        "domain": "Immunization",
    },
    {
        "feature": "Child received measles/MCV 1st dose (%)",
        "label": "Child Measles (MCV1) Vaccination",
        "unit": "%",
        "min": 30.0,
        "max": 100.0,
        "step": 1.0,
        "domain": "Immunization",
    },
    {
        "feature": "Children under 5 stunted (%)",
        "label": "Child Stunting (<5 yrs)",
        "unit": "%",
        "min": 5.0,
        "max": 60.0,
        "step": 1.0,
        "domain": "Child Nutrition",
    },
    {
        "feature": "Children under 5 underweight (%)",
        "label": "Child Underweight (<5 yrs)",
        "unit": "%",
        "min": 5.0,
        "max": 60.0,
        "step": 1.0,
        "domain": "Child Nutrition",
    },
    {
        "feature": "Women (15-49) with 10+ years schooling (%)",
        "label": "Women with 10+ Years Schooling",
        "unit": "%",
        "min": 10.0,
        "max": 100.0,
        "step": 1.0,
        "domain": "Socio-Demographic",
    },
    {
        "feature": "Women 20-24 married before age 18 (%)",
        "label": "Women Married Before Age 18",
        "unit": "%",
        "min": 0.0,
        "max": 60.0,
        "step": 1.0,
        "domain": "Socio-Demographic",
    },
    {
        "feature": "Total fertility rate (children per woman)",
        "label": "Total Fertility Rate (TFR)",
        "unit": "children/woman",
        "min": 1.0,
        "max": 4.5,
        "step": 0.1,
        "domain": "Socio-Demographic",
    },
]

RISK_TIER_THRESHOLDS = [
    (15.0, "Low (<15)"),
    (25.0, "Moderate (15-25)"),
    (35.0, "High (25-35)"),
]


def assign_risk_tier(imr: float) -> str:
    """Categorize IMR estimate into a public-health risk tier."""
    for cutoff, label in RISK_TIER_THRESHOLDS:
        if imr < cutoff:
            return label
    return "Critical (>=35)"


def canonicalize_state_name(name: str) -> str:
    """Normalize state/UT name to match nfhs_full.csv and india_states.geojson."""
    cleaned = str(name).strip()
    return STATE_NAME_CANONICAL.get(cleaned, cleaned)


# Approximate mid-period state population (millions) for birth-weighted / pop-weighted estimation
STATE_POP_MILLIONS: dict[str, float] = {
    "Uttar Pradesh": 231.0,
    "Bihar": 124.0,
    "Maharashtra": 124.0,
    "West Bengal": 98.0,
    "Madhya Pradesh": 85.0,
    "Rajasthan": 79.0,
    "Tamil Nadu": 76.0,
    "Gujarat": 70.0,
    "Karnataka": 67.0,
    "Andhra Pradesh": 53.0,
    "Odisha": 46.0,
    "Jharkhand": 39.0,
    "Telangana": 38.0,
    "Assam": 35.0,
    "Kerala": 35.0,
    "Chhattisgarh": 30.0,
    "Punjab": 30.0,
    "Haryana": 29.0,
    "NCT of Delhi": 20.0,
    "Jammu and Kashmir": 13.0,
    "Uttarakhand": 11.0,
    "Himachal Pradesh": 7.4,
    "Tripura": 4.1,
    "Meghalaya": 3.3,
    "Manipur": 3.2,
    "Nagaland": 2.2,
    "Goa": 1.6,
    "Puducherry": 1.6,
    "Arunachal Pradesh": 1.5,
    "Mizoram": 1.2,
    "Chandigarh": 1.2,
    "Dadra & Nagar Haveli and Daman & Diu": 1.1,
    "Sikkim": 0.68,
    "Andaman and Nicobar Islands": 0.4,
    "Ladakh": 0.3,
    "Lakshadweep": 0.07,
}

FUSION_LAG_FEATURES: list[str] = [
    "imr_lag1",
    "imr_lag2",
    "imr_lag3",
    "imr_med3",
    "imr_ema3",
    "imr_ts5_lin",
    "imr_ts5_log",
    "imr_ts_all_log",
    "imr_ts_slope",
    "imr_ts_log_slope",
    "imr_spike_vs_ts",
    "imr_spike_vs_med3",
    "imr_vel",
    "imr_log_lag1",
]

FUSION_NFHS_FEATURES: list[str] = [
    "maternal_care_index",
    "immunization_index",
    "child_undernutrition_index",
    "early_reproductive_risk_index",
    "education_infra_index",
    "Total fertility rate (children per woman)",
    "Institutional births (%)",
    "ANC: 4+ visits (%)",
    "Women (15-49) with 10+ years schooling (%)",
    "Children under 5 stunted (%)",
    "Children under 5 underweight (%)",
    "Women BMI below normal (%)",
    "Population below age 15 years (%)",
    "Child received measles/MCV 1st dose (%)",
    "PNC for mother within 2 days (%)",
    "Women 20-24 married before age 18 (%)",
]

FUSION_CORE_FEATURES: list[str] = FUSION_LAG_FEATURES + FUSION_NFHS_FEATURES

ALL_INDIA_STATES_36: list[str] = sorted(STATE_POP_MILLIONS.keys())

# Epidemiological direction for each policy lever:
#   -1.0 = protective intervention (higher coverage -> LOWER IMR)
#   +1.0 = risk factor (higher prevalence -> HIGHER IMR)
POLICY_LEVER_DIRECTIONS: dict[str, float] = {
    "ANC: 4+ visits (%)": -1.0,
    "ANC visit in first trimester (%)": -1.0,
    "Institutional births (%)": -1.0,
    "Mother took IFA 100+ days (%)": -1.0,
    "PNC for mother within 2 days (%)": -1.0,
    "Child received BCG (%)": -1.0,
    "Child received measles/MCV 1st dose (%)": -1.0,
    "Children under 5 stunted (%)": +1.0,
    "Children under 5 underweight (%)": +1.0,
    "Women (15-49) with 10+ years schooling (%)": -1.0,
    "Women 20-24 married before age 18 (%)": +1.0,
    "Total fertility rate (children per woman)": +1.0,
}

# One-click curated Indian public-health intervention packages for the Policy Simulator
POLICY_PRESETS: dict[str, dict[str, object]] = {
    "NHM Maternal Care Boost": {
        "description": "Scale 4+ ANC visits, 1st-trimester checkups, institutional deliveries, IFA 100+ days, and 2-day postnatal care to high-performing NHM targets.",
        "targets": {
            "ANC: 4+ visits (%)": 85.0,
            "ANC visit in first trimester (%)": 85.0,
            "Institutional births (%)": 96.0,
            "Mother took IFA 100+ days (%)": 70.0,
            "PNC for mother within 2 days (%)": 90.0,
        },
    },
    "Poshan Abhiyaan Nutrition": {
        "description": "Cut child stunting and underweight prevalence by 10 percentage points (toward national Poshan 2.0 nutrition goals) and boost maternal IFA intake.",
        "deltas": {
            "Children under 5 stunted (%)": -10.0,
            "Children under 5 underweight (%)": -10.0,
            "Mother took IFA 100+ days (%)": +20.0,
        },
    },
    "Girls' Education & Delayed Marriage": {
        "description": "Raise women's 10+ years schooling by 15 percentage points, halve underage marriage (<18 yrs), and bring TFR toward replacement (<= 2.0).",
        "deltas": {
            "Women (15-49) with 10+ years schooling (%)": +15.0,
            "Women 20-24 married before age 18 (%)": -10.0,
            "Total fertility rate (children per woman)": -0.3,
        },
    },
    "Kerala Convergence Package": {
        "description": "Converge all 12 maternal, immunization, nutrition, and female education levers to Kerala's benchmark NFHS-6 profile.",
        "reference_state": "Kerala",
    },
}

# Long-horizon 2025-2050 scenario trajectory profiles (excess-IMR ARR shifts)
SCENARIO_PROFILES: dict[str, dict[str, object]] = {
    "baseline": {
        "label": "Baseline (Current Trajectory)",
        "arr_shift": 0.0,
        "description": "Continuation of India's empirical UN IGME B3 + NFHS-6 convergence curve.",
    },
    "accelerated_sdg": {
        "label": "Accelerated SDG 3.2 (Universal Care)",
        "arr_shift": +0.015,
        "description": "Accelerated +1.5%/yr excess-IMR decline matching top-performing Asian peers via universal ANC, nutrition, and female schooling.",
    },
    "conservative": {
        "label": "Conservative (Slower Progress)",
        "arr_shift": -0.012,
        "description": "Slower -1.2%/yr decline reflecting stalled health investment or regional implementation bottlenecks.",
    },
}

SDG_MILESTONE_THRESHOLDS: tuple[float, ...] = (20.0, 15.0, 12.0)
