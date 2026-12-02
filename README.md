# Unified Indian Infant Mortality Rate (IMR) Prediction Platform (2015–2026)

A leakage-free, **single-model** epidemiological machine-learning platform predicting **India's Infant Mortality Rate (IMR, deaths per 1,000 live births)** across **all 36 Indian States/UTs + All-India**, **all 714 districts**, **Total / Rural / Urban strata**, **any year strictly before 2027 (`2015–2026`)**, **live policy "what-if" interventions**, and **arbitrary external health CSVs** — all unified onto **ONE canonical IMR scale** (**India's official annual RGI SRS-harmonized vital-registration scale**) inside **ONE serialized model artifact (`outputs/models/unified_imr_model.joblib`)**.

---

## Why One Unified Model?

Official **NFHS-6 (2023–24)** fact sheets omitted direct infant and under-five mortality tables (and Manipur was not surveyed), while **NFHS-4/5** reported 5-year retrospective household survey IMR that runs ~5–12 points above India's official annual **Sample Registration System (SRS)** vital-registration IMR. Maintaining two separate models created scale contradictions (e.g., predicting `34.3` vs `44.3` for Uttar Pradesh 2024).

**`UnifiedIMRModel` eliminates that contradiction permanently:**
- **ONE single serialized artifact**: `outputs/models/unified_imr_model.joblib`
- **ONE canonical scale everywhere**: Official annual SRS-harmonized IMR across states, districts, Rural/Urban strata, policy simulations, and custom CSVs.
- **Exact hierarchical reconciliation**:
  - **All-India** is aggregated bottom-up by live-birth weights (`pop × TFR`) across all **36 States/UTs** (`23.54` vs official SRS 2024 `24.0`).
  - **All 714 Districts** reconcile mathematically to their parent state's unified IMR (maximum state-mean reconciliation gap = **`0.0033` IMR pts**).
  - **Policy "What-If" Simulation** starts from each state's exact unified baseline IMR (e.g., Uttar Pradesh 2024 = **`34.33`**, 0.00 baseline gap) and shifts smoothly via exact Monte-Carlo Shapley decomposition.
- **Strict `< 2027` reliability guard**: Supports every year `2015–2026` (validated on both 1-year and 2-year out-of-time horizons) and cleanly rejects speculative multi-decade extrapolation (`year >= 2027`).

---

## Verified Strictly Out-of-Time Accuracy (Untouched 2024 Holdout)

Every validation split below is **100% leak-free**: model selection uses strictly pre-2024 causal rolling CV / State `GroupKFold`, `India` aggregates are excluded from all training folds, and 2024 labels are never touched during feature selection, scaling, imputation, or weighting.

| Operating Regime (Inside `UnifiedIMRModel`) | Strictly Out-of-Time Split | Unweighted $R^2$ | Unweighted WAPE | Unweighted MAE | Pop-Weighted $R^2$ | Pop-Weighted WAPE | Within ±3 / ±5 IMR | 90% PI Cov |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1-Year-Ahead (`h=1`, `Ridge_K16`) — Major-22** *(validates 2025)* | Train `<=2023` → Untouched `2024` | **98.43%** | **96.25%** | **0.78** | **99.03%** | **97.09%** | **100.0% / 100.0%** | **100.0%** |
| **Unified All-34 States Combined (`h=1` Maj-22 + `h=2` Small-12)** | Strictly Pre-2024 → Untouched `2024` | **93.08%** | **90.89%** | **1.58** | **98.83%** | **96.94%** | **79.4% / 91.2%** | **94.1%** |
| **2-Year-Ahead (`h=2`, `Unified_H2_Ensemble`) — Major-22** *(validates 2026)* | Train `<=2022` → Untouched `2024` | **95.45%** | **92.93%** | **1.47** | **96.78%** | **94.33%** | **90.9% / 100.0%** | **100.0%** |
| **2-Year-Ahead (`h=2`) — All 34 States/UTs** | Train `<=2022` → Untouched `2024` | **91.47%** | **88.30%** | — | **96.64%** | — | — | — |
| **Zero-Lag Structural Core (`h=0`, `Unified_Structural_Ensemble`) — Major-22** *(unseen regions / CSVs / policy)* | Train `<=2022` → Untouched `2024` (0 lags) | **83.22%** | **86.81%** | **2.73** | **89.78%** | — | — | — |
| **Zero-Lag District Core (`ElasticNet_Sqrt`, 42 features) — All 34** | Train `<=2022` → Untouched `2024` (0 lags) | **78.18%** | **79.40%** | **3.56** | **77.00%** | **84.33%** | Spearman $\rho$ = **88.8%** | — |
| *Baseline: Lag-Only AR(2) (`h=1`, Major-22)* | Train `<=2023` → Untouched `2024` | 97.46% | 95.60% | 0.91 | 98.84% | 97.24% | 95.5% / 100.0% | — |
| *Baseline: Naive Persistence (`h=1`, Major-22)* | Train `<=2023` → Untouched `2024` | 96.49% | 93.86% | 1.27 | 97.58% | 95.16% | 100.0% / 100.0% | — |
| *Baseline: 2-Year Naive Persistence (`h=2`, Major-22)* | Train `<=2022` → Untouched `2024` | 73.57% | 83.33% | 3.46 | 82.57% | 86.94% | 50.0% / 81.8% | — |

### Headline Unified Predictions (2024–2026)

| Region | Official SRS 2024 | Unified 2024 (OOT) | Unified 2025 Forecast | Unified 2026 Forecast |
|---|---:|---:|---:|---:|
| **All-India (Bottom-Up 36 States)** | **24.0** | **23.54** *(19.7–27.4)* | **22.73** | **22.04** |
| **Uttar Pradesh** | **35.0** | **34.33** *(30.5–38.1)* | **33.73** | **32.66** |
| **Madhya Pradesh** | **36.0** | **35.84** *(32.0–39.7)* | **35.16** | **34.25** |
| **Bihar** | **23.0** | **23.96** *(20.2–27.8)* | **22.58** | **21.66** |
| **Kerala** | **8.0** | **5.93** *(2.1–9.7)* | **7.37** | **7.19** |

---

## System Architecture

### 1. End-to-End Platform Architecture

```mermaid
flowchart TB
    subgraph DataLayer["1. Raw & Reference Data Layer (data/)"]
        D1["nfhs_full.csv<br/>NFHS-3..6 State/UT Indicators<br/>(Total / Rural / Urban)"]
        D2["all_india_nfhs6_district.csv<br/>714 Surveyed Districts<br/>(NFHS-5 & NFHS-6)"]
        D3["srs_panel_2015_2024.csv<br/>Official RGI SRS Panel<br/>(34 States, 2015-2024)"]
        D4["srs_imr_reference.csv &<br/>india_states.geojson<br/>(36 States/UTs + Manipur/India)"]
    end

    subgraph PipelineLayer["2. Canonical Data & Feature Pipeline (src/imr_predictor/data_pipeline.py)"]
        P1["State Harmonization & Cleaning<br/>56 Shift-Free Indicators + 10 Composite Indices"]
        P2["District Prefix Matcher &<br/>DNH UT-Total Deduplicator<br/>(714 Districts x 42 Matched Indicators)"]
        P3["Canonical SRS-Harmonized Builder<br/>Total = Official SRS (2015-2024)<br/>Rural/Urban = SRS x NFHS Area Ratio"]
        P4["Strictly Causal Multi-Lag Engine<br/>14 Spike-Immune Theil-Sen / EMA Features<br/>(h=1: hy <= yr-1 | h=2: hy <= yr-2)"]
    end

    subgraph UnifiedCore["3. ONE Unified Model Artifact (outputs/models/unified_imr_model.joblib)"]
        M1["Dynamic h=1 Refiner (Ridge_K16)<br/>Validates 2024 & Forecasts 2025"]
        M2["Dynamic h=2 Refiner (Unified_H2_Ensemble)<br/>Validates 2024 Smaller-12 & Forecasts 2026"]
        M3["Zero-Lag Structural State Core<br/>(Unified_Structural_Ensemble, 68 Feats)<br/>2015, Ladakh, Rural/Urban, CSVs, Policy"]
        M4["Zero-Lag District Structural Core<br/>(ElasticNet_Sqrt, 54 Feats)<br/>714-District Parent-State Reconciliation"]
        M5["Conformal 90% PI Calibrator +<br/>Built-In 36-State & 714-District KB"]
    end

    subgraph DeliveryLayer["4. Unified Outputs, CLI & Interactive Dashboard"]
        O1["outputs/predictions/<br/>unified_state_imr_2015_2026.csv<br/>nfhs6_state_imr_predictions.csv<br/>nfhs6_district_imr_estimates.csv"]
        O2["outputs/metrics/ & figures/<br/>evaluation_report.json + 6 PNG Charts"]
        O3["Universal CLI<br/>scripts/predict_dataset.py<br/>(--state / --district / --year / --input CSV)"]
        O4["4-Tab Streamlit Dashboard<br/>app/streamlit_app.py<br/>Explorer, 714 Districts, Simulator, Validation"]
    end

    D1 --> P1 --> P3
    D3 --> P3
    D3 --> P4
    D1 --> P4
    D2 --> P2
    D4 --> M5

    P3 --> M3
    P3 --> M4
    P2 --> M4
    P4 --> M1
    P4 --> M2
    M1 & M2 & M3 & M4 --> M5

    M5 --> O1
    M5 --> O2
    M5 --> O3
    M5 --> O4
    O1 & O2 & D4 --> O4
```

### 2. Internal Routing & Hierarchical Reconciliation Inside `UnifiedIMRModel`

```mermaid
flowchart LR
    Q["User / App / CLI Query<br/>(state, district, area, year, overrides, or CSV)"] --> CheckYear{"Region Query?<br/>2015 <= year <= 2026?"}
    CheckYear -- "year >= 2027" --> Guard["Raise ValueError<br/>(Verified < 2027 Horizon Guard)"]
    CheckYear -- "External CSV" --> CSV["predict_dataframe()<br/>State Schema -> f_struct (68 feats)<br/>Compact Schema -> f_struct_dist (54 feats)"]
    CheckYear -- "Valid Year (2015-2026)" --> Type{"Query Granularity"}

    Type -- "state == 'India'" --> Ind["Bottom-Up Live-Birth Aggregation<br/>sum(pop_s * TFR_s * y_hat_s) / sum(pop_s * TFR_s)<br/>Across All 36 States/UTs"]
    Type -- "Single State/UT" --> Hist{"Pre-Target SRS Gap<br/>(hy < year, hy <= 2024)"}
    Hist -- "gap == 1 (e.g. 2016-2024 Maj-22, 2025)" --> H1["Dynamic h=1 Refiner (Ridge_K16)<br/>2024 uses strictly <=2023 OOT weights"]
    Hist -- "gap == 2 (e.g. 2024 Small-12, 2026)" --> H2["Dynamic h=2 Refiner (Unified_H2_Ensemble)<br/>2024 uses strictly <=2022 OOT weights"]
    Hist -- "gap == 0 (2015, Ladakh)" --> H0["Zero-Lag Structural Core<br/>(Unified_Structural_Ensemble)"]
    Hist -- "Manipur (Unsurveyed NFHS-6)" --> Man["SRS 2023-24 Anchored Profile (2.0)"]

    H1 & H2 & H0 & Man --> Stratum{"Area == Total?"}
    Stratum -- "Total" --> OutState["Canonical State IMR + Conformal 90% PI"]
    Stratum -- "Rural / Urban" --> RU["Multiplicative Area Reconciliation<br/>y_hat(s, area) = y_hat(s, Total) * clip(f_struct(area)/f_struct(Total), 0.50, 1.65)"]

    Type -- "District (714 Districts)" --> Dist["Parent State Total IMR x<br/>Normalized District Ecological Ratio<br/>mean_{d in s}(y_hat_d) == y_hat_s (Gap <= 0.0033)"]
    Type -- "Policy What-If" --> Pol["Unified Baseline y_hat(s, area, yr) +<br/>(f_struct(x_sim) - f_struct(x_base)) +<br/>Exact Monte-Carlo Shapley Waterfall"]
```

### 3. Strictly Leak-Free Multi-Horizon Training & Validation Pipeline

```mermaid
flowchart TD
    Raw["NFHS-4/5/6 + Official RGI SRS (2015-2024)<br/>(India aggregate strictly excluded from training)"] --> Split1["h=1 Dynamic Split<br/>Train <= 2023 -> Untouched 2024 (Maj-22)"]
    Raw --> Split2["h=2 Dynamic Split<br/>Train <= 2022 -> Untouched 2024 (All-34 & Maj-22)"]
    Raw --> Split0["h=0 Zero-Lag Structural Split<br/>Train <= 2022 (Total+Rural+Urban) -> Untouched 2024 Total"]

    Split1 --> CV1["Causal Expanding-Window CV (2021-2023)<br/>Winner: Ridge_K16 (98.43% R2, 96.25% WAPE)"]
    Split2 --> CV2["Causal 2-Yr Rolling CV (2021-2023)<br/>Winner: Unified_H2_Ensemble (95.45% R2, 92.93% WAPE)"]
    Split0 --> CV0["5-Fold State GroupKFold (Pre-2023)<br/>Winner: Unified_Structural_Ensemble (89.78% PopWt R2)"]

    CV1 --> Cal1["LOSO CV (34 States, 2018-2024)<br/>Split-Conformal q90 (h1_major, h1_all)"]
    CV2 --> Cal2["LOSO CV (34 States, 2019-2024)<br/>Split-Conformal q90 (h2_major, h2_all)"]
    CV0 --> Cal0["State-Cluster Bootstrap (n=25) +<br/>Conformal q90 + OOF Permutation Importance"]

    Cal1 & Cal2 & Cal0 --> Export["Single Serialized Artifact:<br/>outputs/models/unified_imr_model.joblib"]
```

### 4. Interactive Inference & Policy Simulation Sequence

```mermaid
sequenceDiagram
    actor User as Public Health Analyst / User
    participant UI as Streamlit Dashboard / CLI
    participant Model as UnifiedIMRModel (unified_imr_model.joblib)
    participant Core as Structural Core + Shapley Engine

    User->>UI: Select State (e.g., Uttar Pradesh), Year (2024), Area (Total)
    UI->>Model: predict_region("Uttar Pradesh", year=2024, area="Total")
    Model-->>UI: 34.33 IMR (90% PI: 30.5-38.1, Official SRS: 35.0)
    User->>UI: Move Policy Sliders (ANC 4+, Schooling, Stunting, TFR)
    UI->>Model: simulate_policy("Uttar Pradesh", overrides, year=2024)
    Model->>Core: Recompute 10 Composite Indices & delta = f_struct(x_sim) - f_struct(x_base)
    Core->>Core: Monte-Carlo Shapley Attribution (exact additivity to delta)
    Core-->>Model: Simulated IMR + Exact Waterfall Contributions
    Model-->>UI: Updated IMR, Infant Lives Saved / 100k Births & Waterfall Chart
```

---

## Quickstart & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Re-Run the Full Unified Pipeline (Data → Training → Validation → Predictions → 6 Figures)
```bash
PYTHONPATH=src python3 scripts/run_pipeline.py
```

### 3. Query ANY State, District, Area, Year (`2015–2026`), or Custom CSV via CLI
```bash
# Single state & year (< 2027)
PYTHONPATH=src python3 scripts/predict_dataset.py --state "Uttar Pradesh" --year 2024

# 2026 forward forecast for Kerala
PYTHONPATH=src python3 scripts/predict_dataset.py --state "Kerala" --year 2026

# Rural stratum forecast for Bihar 2025
PYTHONPATH=src python3 scripts/predict_dataset.py --state "Bihar" --year 2025 --area Rural

# Full historical + forecast trajectory (2015-2026)
PYTHONPATH=src python3 scripts/predict_dataset.py --state "Uttar Pradesh" --years 2018-2026

# Any of the 714 Indian districts (reconciled to parent state)
PYTHONPATH=src python3 scripts/predict_dataset.py --state "Uttar Pradesh" --district "Lucknow" --year 2024

# Predict on any external health CSV (long or wide, full or partial columns)
PYTHONPATH=src python3 scripts/predict_dataset.py --input your_health_data.csv --output predictions.csv
```

### 4. Launch the 4-Tab Interactive Streamlit Dashboard
```bash
streamlit run app/streamlit_app.py
```

### 5. Run the Automated Test Suite
```bash
PYTHONPATH=src pytest -v tests
```

---

## Repository Structure

```text
├── app/
│   └── streamlit_app.py                      # 4-tab unified interactive dashboard (Explorer, 714 Districts, Simulator, Validation)
├── data/
│   ├── raw/
│   │   ├── nfhs_full.csv                     # Harmonized NFHS-3..6 state/UT factsheets
│   │   ├── all_india_nfhs6_district.csv      # NFHS-5 & NFHS-6 district factsheets (714 districts)
│   │   └── india_states.geojson              # 36 Indian States/UTs map polygons
│   ├── reference/
│   │   ├── srs_panel_2015_2024.csv           # Official RGI SRS annual IMR panel (34 states, 2015-2024)
│   │   └── srs_imr_reference.csv             # Official SRS 2023-24 reference (36 rows incl. India & Manipur)
│   └── processed/                            # Auto-generated tidy state, district, and unified causal panels
├── outputs/
│   ├── models/
│   │   └── unified_imr_model.joblib          # ONE single unified production model for all of India (2015-2026)
│   ├── predictions/
│   │   ├── unified_state_imr_2015_2026.csv   # All 36 States/UTs + India across 2015-2026 (Total + 2024-26 Rural/Urban)
│   │   ├── nfhs6_state_imr_predictions.csv   # 2024/2025/2026 state summary + Shapley drivers + 56 NFHS-6 features
│   │   └── nfhs6_district_imr_estimates.csv  # All 714 districts reconciled to parent state (2024-2026)
│   ├── metrics/
│   │   ├── evaluation_report.json            # Full leak-free validation & reconciliation report
│   │   ├── unified_h1_model_comparison.csv   # 1-yr ahead causal CV & unseen 2024 benchmark
│   │   ├── unified_h2_model_comparison.csv   # 2-yr ahead causal CV & unseen 2024 benchmark (validates 2026)
│   │   ├── unified_structural_comparison.csv # 0-lag structural core GroupKFold & unseen 2024 benchmark
│   │   ├── unified_2024_backtest_all34.csv   # Per-state untouched 2024 errors (All 34 SRS states)
│   │   ├── unified_2024_h2_backtest_all34.csv# Per-state untouched 2024 2-yr-ahead errors (All 34 SRS states)
│   │   ├── feature_importance.csv            # OOF permutation importance on canonical IMR
│   │   └── partial_dependence.json           # 1D partial dependence curves for top structural predictors
│   └── figures/                              # 6 publication-grade diagnostic & forecast PNGs
├── scripts/
│   ├── run_pipeline.py                       # End-to-end unified training, validation, inference & plotting CLI
│   └── predict_dataset.py                    # Universal single-query & external CSV prediction CLI
├── src/imr_predictor/
│   ├── config.py                             # Feature specs, district prefix maps, policy levers, population weights
│   ├── data_pipeline.py                      # Cleaning, feature engineering, canonical & multi-horizon panel builders
│   ├── modeling.py                           # Target transforms, blenders, conformal PIs, Shapley & fusion candidates
│   ├── unified_model.py                      # UnifiedIMRModel class, hierarchical reconciliation & unified trainer
│   ├── inference.py                          # State trajectories (2015-2026), reconciled 714 districts & JSON reports
│   └── reporting.py                          # 6 unified matplotlib/seaborn publication figures
├── tests/
│   ├── test_pipeline.py                      # Data parsing, schema, GeoJSON & causal alignment tests
│   └── test_modeling_and_inference.py        # Single-artifact, zero-leakage, <2027 guard, reconciliation, CLI & simulator tests
└── requirements.txt
```

---

## Diagnostic Figures Gallery

- `outputs/figures/01_unified_model_accuracy_overview.png` — Unseen 2024 accuracy across `h=1`, `All-34`, `h=2`, and `h=0` vs Naive & AR(2) baselines.
- `outputs/figures/02_unseen_2024_backtest_all34.png` — Strictly out-of-time 2024 actual vs predicted IMR across all 34 SRS states with 90% PIs.
- `outputs/figures/03_unseen_2024_h2_validation.png` — 2-year-ahead validation (`Train <=2022 → Unseen 2024`) validating our `2026` forecast horizon.
- `outputs/figures/04_india_state_trajectories_2015_2026.png` — All 36 States/UTs 2024 vs Official SRS & 2026 forecast rankings.
- `outputs/figures/05_feature_importance_drivers.png` — Top 15 structural IMR predictors across India (OOF permutation importance).
- `outputs/figures/06_district_risk_distribution.png` — Reconciled 714-district unified IMR distribution and public-health risk tiers.

---

## Data Provenance & Governance

- **NFHS-3 to NFHS-6 Harmonized State Panel:** IIPS / MoHFW NFHS fact sheets (`drpakhare/NFHS-6`, AIIMS Bhopal).
- **NFHS-5 & NFHS-6 Provisional District Factsheets:** 714 districts across 35 surveyed States/UTs (`nabinpatra007/nfhs6-district-data-india`), with Dadra & Nagar Haveli UT-total deduplication and IIPS small-sample (`*` / parenthesised) reliability labeling.
- **Official Annual Vital Registration Benchmarks:** Registrar General of India (RGI) Sample Registration System (SRS) Statistical Reports (`2015–2024`).
- **Disclaimer:** District IMR values are ecologically reconciled estimates (direct district IMR is not published in NFHS fact sheets); `year >= 2027` predictions are intentionally blocked to avoid unvalidated multi-decade extrapolation.
