"""Configuration, canonical indicator lists, state mappings, SDG 3.2 targets, and policy definitions (v7.0)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

MODEL_VERSION = "7.0.0"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATA_REF_DIR = PROJECT_ROOT / "data" / "reference"
DATA_CHECKSUMS_PATH = PROJECT_ROOT / "data" / "checksums.sha256"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
METRICS_DIR = OUTPUTS_DIR / "metrics"
FIGURES_DIR = OUTPUTS_DIR / "figures"
PAPER_DIR = PROJECT_ROOT / "paper"

RAW_STATE_CSV = DATA_RAW_DIR / "nfhs_full.csv"
RAW_DISTRICT_CSV = DATA_RAW_DIR / "all_india_nfhs6_district.csv"
RAW_GEOJSON = DATA_RAW_DIR / "india_states.geojson"
RAW_DISTRICT_GEOJSON = DATA_RAW_DIR / "india_districts.geojson"

SRS_REFERENCE_CSV = DATA_REF_DIR / "srs_imr_reference.csv"
SRS_PANEL_CSV = DATA_REF_DIR / "srs_panel_2015_2024.csv"
SRS_HISTORICAL_CSV = DATA_REF_DIR / "srs_historical_1971_2024.csv"
SRS_CBR_REFERENCE_CSV = DATA_REF_DIR / "srs_cbr_reference.csv"
OWID_IGME_CSV = DATA_REF_DIR / "owid_un_igme_imr.csv"
OWID_NMR_CSV = DATA_REF_DIR / "owid_un_igme_nmr.csv"
OWID_U5MR_CSV = DATA_REF_DIR / "owid_un_igme_u5mr.csv"
AHS_DISTRICT_RAW_CSV = DATA_REF_DIR / "ahs_2012_13_district_raw.csv"
AHS_DISTRICT_BENCHMARK_CSV = DATA_REF_DIR / "ahs_2012_13_district_benchmark.csv"
CENSUS_2011_DISTRICTS_CSV = DATA_REF_DIR / "census_2011_districts.csv"
DISTRICT_POPULATION_CSV = DATA_REF_DIR / "district_population.csv"

PROCESSED_STATE_CSV = DATA_PROCESSED_DIR / "state_panel_nfhs3_to_6.csv"
PROCESSED_STATE_PARQUET = DATA_PROCESSED_DIR / "state_panel_nfhs3_to_6.parquet"
PROCESSED_DISTRICT_NFHS6_CSV = DATA_PROCESSED_DIR / "district_nfhs6_wide.csv"
PROCESSED_DISTRICT_NFHS5_CSV = DATA_PROCESSED_DIR / "district_nfhs5_wide.csv"
PROCESSED_UNIFIED_PANEL_CSV = DATA_PROCESSED_DIR / "unified_canonical_panel_2015_2050.csv"

# Decoupled versioned v7.0 model artifact bundle (replaces monolithic pickle)
UNIFIED_BUNDLE_DIR = MODELS_DIR / "unified_v7"
UNIFIED_MODEL_PATH = UNIFIED_BUNDLE_DIR

MIN_SUPPORTED_YEAR = 1971
NFHS4_START_YEAR = 2015
MAX_SUPPORTED_YEAR = 2050

TARGET_NMR = "Neonatal mortality rate (per 1000)"
TARGET_IMR = "Infant mortality rate (per 1000)"
TARGET_U5MR = "Under-five mortality rate (per 1000)"

# Survey fieldwork midpoint years (for historical alignment & panel wave matching)
ROUND_YEAR_MAP: dict[str, float] = {
    "NFHS-3": 2006.0,
    "NFHS-4": 2016.0,
    "NFHS-5": 2020.0,
    "NFHS-6": 2024.0,
}

# Strict public availability years for zero-look-ahead forecasting:
# NFHS-3 (2005-06 -> 2007), NFHS-4 (2015-16 -> 2017), NFHS-5 (2019-21 -> 2021), NFHS-6 (2023-24 -> 2025).
NFHS_ROUND_RELEASE_YEAR: dict[str, int] = {
    "NFHS-3": 2007,
    "NFHS-4": 2017,
    "NFHS-5": 2021,
    "NFHS-6": 2025,
}

# Distal socioeconomic & environmental control indicators available in NFHS-3/4/5
DISTAL_CONTROL_FEATURES: list[str] = [
    "Households using improved sanitation facility (%)",
    "Households using clean fuel for cooking (%)",
    "Children under 5 birth registered (%)",
]

# Noisy/confounded proxies pruned from explainability surfaces and causal feature sets
CONFOUNDED_PROXY_FEATURES: set[str] = {
    "Men overweight/obese (%)",
    "Women overweight/obese (%)",
    "Mother received MCP card (%)",
    "FP: Female sterilization (%)",
    "FP: Male sterilization (%)",
    "adult_overweight_index",
    "nutrition_gradient_index",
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

# Clean structural features pruning confounded proxies for transparent modeling & explainability
STATE_CLEAN_BASE_FEATURES: list[str] = [f for f in STATE_BASE_FEATURES if f not in CONFOUNDED_PROXY_FEATURES]
STATE_CLEAN_ENGINEERED_FEATURES: list[str] = [f for f in ENGINEERED_FEATURES if f not in CONFOUNDED_PROXY_FEATURES]
STATE_MODEL_FEATURES: list[str] = STATE_CLEAN_BASE_FEATURES + STATE_CLEAN_ENGINEERED_FEATURES + STRATA_FEATURES
STATE_ALL_FEATURES: list[str] = STATE_BASE_FEATURES + ENGINEERED_FEATURES + STRATA_FEATURES

# Prefix-based matching from normalized district indicator text -> canonical state feature name.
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

DISTRICT_BASE_FEATURES: list[str] = [canonical for _, canonical in DISTRICT_INDICATOR_PREFIXES]
DISTRICT_CLEAN_BASE_FEATURES: list[str] = [f for f in DISTRICT_BASE_FEATURES if f not in CONFOUNDED_PROXY_FEATURES]
DISTRICT_MODEL_FEATURES: list[str] = DISTRICT_CLEAN_BASE_FEATURES + STATE_CLEAN_ENGINEERED_FEATURES + STRATA_FEATURES

# Map external/district/GeoJSON/Census state variants -> canonical nfhs_full.csv state names
STATE_NAME_CANONICAL: dict[str, str] = {
    "A & N Islands": "Andaman and Nicobar Islands",
    "ANDAMAN AND NICOBAR ISLANDS": "Andaman and Nicobar Islands",
    "Andaman And Nicobar Islands": "Andaman and Nicobar Islands",
    "Andaman & Nicobar Islands": "Andaman and Nicobar Islands",
    "ANDHRA PRADESH": "Andhra Pradesh",
    "ARUNACHAL PRADESH": "Arunachal Pradesh",
    "ASSAM": "Assam",
    "BIHAR": "Bihar",
    "CHANDIGARH": "Chandigarh",
    "CHHATTISGARH": "Chhattisgarh",
    "DNHDD": "Dadra & Nagar Haveli and Daman & Diu",
    "DADRA AND NAGAR HAVELI": "Dadra & Nagar Haveli and Daman & Diu",
    "DAMAN AND DIU": "Dadra & Nagar Haveli and Daman & Diu",
    "Dadra & Nagar Haveli And Daman & Diu": "Dadra & Nagar Haveli and Daman & Diu",
    "Dadra & Nagar Haveli and Daman & Diu": "Dadra & Nagar Haveli and Daman & Diu",
    "GOA": "Goa",
    "GUJARAT": "Gujarat",
    "HARYANA": "Haryana",
    "HIMACHAL PRADESH": "Himachal Pradesh",
    "JAMMU AND KASHMIR": "Jammu and Kashmir",
    "Jammu And Kashmir": "Jammu and Kashmir",
    "Jammu & Kashmir": "Jammu and Kashmir",
    "JHARKHAND": "Jharkhand",
    "KARNATAKA": "Karnataka",
    "KERALA": "Kerala",
    "LADAKH": "Ladakh",
    "LAKSHADWEEP": "Lakshadweep",
    "MADHYA PRADESH": "Madhya Pradesh",
    "MAHARASHTRA": "Maharashtra",
    "MANIPUR": "Manipur",
    "MEGHALAYA": "Meghalaya",
    "MIZORAM": "Mizoram",
    "NAGALAND": "Nagaland",
    "NCT OF DELHI": "NCT of Delhi",
    "Nct Of Delhi": "NCT of Delhi",
    "Delhi": "NCT of Delhi",
    "DELHI": "NCT of Delhi",
    "NCT of Delhi": "NCT of Delhi",
    "ODISHA": "Odisha",
    "ORISSA": "Odisha",
    "Orissa": "Odisha",
    "PUDUCHERRY": "Puducherry",
    "PONDICHERRY": "Puducherry",
    "Pondicherry": "Puducherry",
    "PUNJAB": "Punjab",
    "RAJASTHAN": "Rajasthan",
    "SIKKIM": "Sikkim",
    "TAMIL NADU": "Tamil Nadu",
    "TELANGANA": "Telangana",
    "TRIPURA": "Tripura",
    "UTTAR PRADESH": "Uttar Pradesh",
    "UTTARAKHAND": "Uttarakhand",
    "UTTARANCHAL": "Uttarakhand",
    "WEST BENGAL": "West Bengal",
}

# Interactive policy levers for the What-If Simulator
POLICY_LEVERS: list[dict[str, Any]] = [
    {
        "feature": "ANC: 4+ visits (%)",
        "label": "4+ Antenatal Care (ANC) Visits",
        "unit": "%",
        "min": 10.0,
        "max": 100.0,
        "step": 1.0,
        "domain": "Maternal Care",
        "unit_cost_inr_per_birth_10pp": 320.0,
    },
    {
        "feature": "ANC visit in first trimester (%)",
        "label": "First-Trimester ANC Checkup",
        "unit": "%",
        "min": 15.0,
        "max": 100.0,
        "step": 1.0,
        "domain": "Maternal Care",
        "unit_cost_inr_per_birth_10pp": 180.0,
    },
    {
        "feature": "Institutional births (%)",
        "label": "Institutional Deliveries",
        "unit": "%",
        "min": 20.0,
        "max": 100.0,
        "step": 1.0,
        "domain": "Maternal Care",
        "unit_cost_inr_per_birth_10pp": 850.0,
    },
    {
        "feature": "Mother took IFA 100+ days (%)",
        "label": "Maternal IFA 100+ Days",
        "unit": "%",
        "min": 5.0,
        "max": 100.0,
        "step": 1.0,
        "domain": "Maternal Care",
        "unit_cost_inr_per_birth_10pp": 140.0,
    },
    {
        "feature": "PNC for mother within 2 days (%)",
        "label": "Postnatal Care Within 2 Days",
        "unit": "%",
        "min": 20.0,
        "max": 100.0,
        "step": 1.0,
        "domain": "Maternal Care",
        "unit_cost_inr_per_birth_10pp": 240.0,
    },
    {
        "feature": "Child received BCG (%)",
        "label": "Child BCG Vaccination",
        "unit": "%",
        "min": 40.0,
        "max": 100.0,
        "step": 1.0,
        "domain": "Immunization",
        "unit_cost_inr_per_birth_10pp": 110.0,
    },
    {
        "feature": "Child received measles/MCV 1st dose (%)",
        "label": "Child Measles (MCV1) Vaccination",
        "unit": "%",
        "min": 30.0,
        "max": 100.0,
        "step": 1.0,
        "domain": "Immunization",
        "unit_cost_inr_per_birth_10pp": 130.0,
    },
    {
        "feature": "Children under 5 stunted (%)",
        "label": "Child Stunting (<5 yrs)",
        "unit": "%",
        "min": 5.0,
        "max": 60.0,
        "step": 1.0,
        "domain": "Child Nutrition",
        "unit_cost_inr_per_birth_10pp": 780.0,
    },
    {
        "feature": "Children under 5 underweight (%)",
        "label": "Child Underweight (<5 yrs)",
        "unit": "%",
        "min": 5.0,
        "max": 60.0,
        "step": 1.0,
        "domain": "Child Nutrition",
        "unit_cost_inr_per_birth_10pp": 680.0,
    },
    {
        "feature": "Women (15-49) with 10+ years schooling (%)",
        "label": "Women with 10+ Years Schooling",
        "unit": "%",
        "min": 10.0,
        "max": 100.0,
        "step": 1.0,
        "domain": "Socio-Demographic",
        "unit_cost_inr_per_birth_10pp": 1650.0,
    },
    {
        "feature": "Women 20-24 married before age 18 (%)",
        "label": "Women Married Before Age 18",
        "unit": "%",
        "min": 0.0,
        "max": 60.0,
        "step": 1.0,
        "domain": "Socio-Demographic",
        "unit_cost_inr_per_birth_10pp": 490.0,
    },
    {
        "feature": "Total fertility rate (children per woman)",
        "label": "Total Fertility Rate (TFR)",
        "unit": "children/woman",
        "min": 1.0,
        "max": 4.5,
        "step": 0.1,
        "domain": "Socio-Demographic",
        "unit_cost_inr_per_birth_10pp": 420.0,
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
    if cleaned in STATE_NAME_CANONICAL:
        return STATE_NAME_CANONICAL[cleaned]
    upper = cleaned.upper()
    if upper in STATE_NAME_CANONICAL:
        return STATE_NAME_CANONICAL[upper]
    return cleaned


# Mid-2024 state population (millions), aligned with MoHFW National Commission on Population projections
STATE_POP_MILLIONS: dict[str, float] = {
    "Uttar Pradesh": 238.0,
    "Bihar": 129.0,
    "Maharashtra": 127.5,
    "West Bengal": 99.7,
    "Madhya Pradesh": 87.7,
    "Rajasthan": 82.0,
    "Tamil Nadu": 77.2,
    "Gujarat": 72.7,
    "Karnataka": 68.2,
    "Andhra Pradesh": 53.4,
    "Odisha": 46.7,
    "Jharkhand": 40.1,
    "Telangana": 38.3,
    "Assam": 36.2,
    "Kerala": 35.9,
    "Chhattisgarh": 30.6,
    "Punjab": 31.0,
    "Haryana": 30.6,
    "NCT of Delhi": 21.8,
    "Jammu and Kashmir": 13.7,
    "Uttarakhand": 11.8,
    "Himachal Pradesh": 7.5,
    "Tripura": 4.2,
    "Meghalaya": 3.4,
    "Manipur": 3.3,
    "Nagaland": 2.3,
    "Goa": 1.6,
    "Puducherry": 1.7,
    "Arunachal Pradesh": 1.6,
    "Mizoram": 1.3,
    "Chandigarh": 1.25,
    "Dadra & Nagar Haveli and Daman & Diu": 1.35,
    "Sikkim": 0.70,
    "Andaman and Nicobar Islands": 0.40,
    "Ladakh": 0.30,
    "Lakshadweep": 0.07,
}

# Official RGI SRS 2023 Crude Birth Rate (live births per 1,000 population) anchored to All-India 18.4
STATE_SRS_CBR_2023: dict[str, float] = {
    "Bihar": 25.8,
    "Uttar Pradesh": 23.6,
    "Rajasthan": 22.9,
    "Madhya Pradesh": 22.5,
    "Chhattisgarh": 22.3,
    "Meghalaya": 21.8,
    "Jharkhand": 21.2,
    "Assam": 19.6,
    "Haryana": 18.4,
    "Gujarat": 18.3,
    "Odisha": 17.3,
    "Uttarakhand": 16.0,
    "Karnataka": 15.5,
    "Telangana": 15.4,
    "Arunachal Pradesh": 15.4,
    "Jammu and Kashmir": 14.6,
    "Andhra Pradesh": 14.6,
    "NCT of Delhi": 14.2,
    "West Bengal": 14.2,
    "Maharashtra": 14.0,
    "Himachal Pradesh": 14.0,
    "Punjab": 13.8,
    "Mizoram": 13.6,
    "Manipur": 13.0,
    "Puducherry": 12.8,
    "Chandigarh": 12.6,
    "Dadra & Nagar Haveli and Daman & Diu": 18.2,
    "Ladakh": 13.5,
    "Kerala": 12.3,
    "Nagaland": 12.2,
    "Tamil Nadu": 12.0,
    "Tripura": 12.1,
    "Goa": 11.4,
    "Sikkim": 12.6,
    "Lakshadweep": 12.8,
    "Andaman and Nicobar Islands": 10.6,
}

# Approximate annual demographic growth rate near 2024 (tapers toward 0 by 2050 per NCP/UN projections)
STATE_POP_GROWTH_2024: dict[str, float] = {
    "Bihar": 0.0155,
    "Uttar Pradesh": 0.0120,
    "Meghalaya": 0.0145,
    "Rajasthan": 0.0115,
    "Madhya Pradesh": 0.0110,
    "Jharkhand": 0.0115,
    "Chhattisgarh": 0.0105,
    "Gujarat": 0.0100,
    "Haryana": 0.0105,
    "NCT of Delhi": 0.0140,
    "Assam": 0.0095,
    "Uttarakhand": 0.0090,
    "Jammu and Kashmir": 0.0085,
    "Maharashtra": 0.0075,
    "Odisha": 0.0070,
    "Karnataka": 0.0070,
    "Telangana": 0.0065,
    "Punjab": 0.0060,
    "West Bengal": 0.0045,
    "Andhra Pradesh": 0.0035,
    "Himachal Pradesh": 0.0040,
    "Tamil Nadu": 0.0030,
    "Kerala": 0.0025,
}


def project_state_population_millions(state: str, year: int) -> float:
    """Project mid-year state population (millions) dynamically across 1971-2050."""
    base_pop = float(STATE_POP_MILLIONS.get(state, 1.0))
    g24 = float(STATE_POP_GROWTH_2024.get(state, 0.0065))
    dt = float(year - 2024)
    if dt >= 0:
        # Logistic demographic deceleration: growth rate decays smoothly (~4%/yr) toward stabilization by 2050
        eff_cum_growth = g24 * (1.0 - float(2.718281828459045 ** (-0.04 * dt))) / 0.04
        return float(base_pop * (2.718281828459045 ** eff_cum_growth))
    # Historical backward scaling (mildly faster historical growth pre-2024)
    g_hist = min(g24 * 1.25, 0.020)
    return float(max(base_pop * (2.718281828459045 ** (g_hist * dt)), base_pop * 0.35))


def project_state_annual_births_thousands(state: str, year: int) -> float:
    """Project annual live births (thousands) using official SRS 2023 CBR and dynamic state population."""
    if state == "India":
        return float(sum(project_state_annual_births_thousands(st, year) for st in ALL_INDIA_STATES_36))
    pop_m = project_state_population_millions(state, year)
    cbr23 = float(STATE_SRS_CBR_2023.get(state, 17.0))
    dt = float(year - 2023)
    # Empirical Indian CBR secular decline (~1.4%/yr forward toward floor 9.5, ~1.5%/yr steeper backward)
    if dt >= 0:
        cbr_yr = max(9.5, 9.5 + (cbr23 - 9.5) * float(2.718281828459045 ** (-0.022 * dt)))
    else:
        cbr_yr = min(40.0, cbr23 * float(2.718281828459045 ** (-0.015 * dt)))
    return float(pop_m * cbr_yr)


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
#   -1.0 = protective intervention (higher coverage -> LOWER mortality)
#   +1.0 = risk factor (higher prevalence -> HIGHER mortality)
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

POLICY_PRESETS: dict[str, dict[str, Any]] = {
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
        "description": "Raise women's 10+ years schooling by 15 percentage points, cut underage marriage (<18 yrs) by 10pp, and bring TFR toward replacement (<= 2.0).",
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

SCENARIO_PROFILES: dict[str, dict[str, Any]] = {
    "baseline": {
        "label": "Baseline (Current Trajectory)",
        "arr_shift": 0.0,
        "description": "Continuation of India's empirical state-space UN IGME B3 + NFHS-6 convergence curve.",
    },
    "accelerated_sdg": {
        "label": "Accelerated SDG 3.2 (Universal Care)",
        "arr_shift": +0.015,
        "description": "Accelerated +1.5%/yr excess-mortality decline matching top-performing Asian peers via universal ANC, SNCU neonatal care, nutrition, and female schooling.",
    },
    "conservative": {
        "label": "Conservative (Slower Progress)",
        "arr_shift": -0.012,
        "description": "Slower -1.2%/yr decline reflecting stalled health investment or regional implementation bottlenecks.",
    },
}

# Official UN Sustainable Development Goal 3.2 thresholds (NMR <= 12, U5MR <= 25)
SDG32_NMR_TARGET: float = 12.0
SDG32_U5MR_TARGET: float = 25.0

# National IMR convergence benchmarks (distinct from UN SDG 3.2)
IMR_MILESTONE_THRESHOLDS: tuple[float, ...] = (20.0, 15.0, 12.0)
SDG_MILESTONE_THRESHOLDS: tuple[float, ...] = IMR_MILESTONE_THRESHOLDS
