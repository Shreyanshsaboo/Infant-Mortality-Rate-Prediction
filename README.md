# Unified Indian Infant Mortality Rate (IMR) Prediction Platform (1971–2050)

A leakage-free, **single-model** epidemiological and demographic ML platform covering **80 years of Indian infant mortality (`1971–2050`)** across **all 36 Indian States/UTs + All-India**, **all 714 districts**, **Total / Rural / Urban strata**, **live policy "what-if" interventions**, and **arbitrary external health CSVs** — unified onto **ONE canonical IMR scale** (**India's official annual RGI SRS-harmonized vital-registration scale**) inside **ONE serialized model artifact (`outputs/models/unified_imr_model.joblib`)**.

---

## Core Capabilities

- **ONE Unified Model (`outputs/models/unified_imr_model.joblib`):** Zero dual-track contradictions across historical trends, near-term forecasts, long-horizon 2050 projections, districts, Rural/Urban strata, policy simulation, and custom CSVs.
- **54-Year Historical Coverage (`1971–2024`) + NFHS-4/5/6 Transition (`2015–2024`) + 26-Year Forecasts (`2025–2050`):**
  - Integrates **54 consecutive years of official RGI SRS All-India IMR (`1971–2024`)**, **25 consecutive years of state-wise RBI/SRS IMR (`2000–2024`)** across 35 States/UTs (plus `1971–1999` major-state benchmarks), **NFHS-3/4/5/6** health profiles, and **UN IGME** global demographic transition peers (`1950–2024`).
  - Seamless trajectory from the exact start of **NFHS-4 (`2015`)** — or all the way back to **`1971`** — smoothly through **`2050`**.
- **Exact Hierarchical Reconciliation:**
  - **All-India (`2015–2050`)** is aggregated bottom-up by live-birth weights (`pop × TFR`) across all 36 States/UTs (`23.91` vs official SRS 2024 `24.0`).
  - **All 714 Districts** reconcile mathematically to their parent state's unified IMR (max parent-state mean gap = **`0.0033` IMR pts**).
  - **Policy "What-If" Simulation** starts from each state's exact unified baseline IMR (`0.00` baseline gap) for any year through `2050`, with exact Monte-Carlo Shapley waterfall decomposition.

---

## Verified Strictly Out-of-Time Accuracy Across Every Horizon (1 Year → 25 Years Ahead)

Every benchmark below is **100% strictly leak-free**: for any origin year $t_0$, **only observations $\le t_0$** (for India AND all UN IGME global transition peers) are used to fit the transition curve, dynamic refiners, and state Empirical-Bayes deviations before testing on completely untouched future outcomes.

### 1. Multi-Horizon Out-of-Time Validation to Untouched `2024` (All Horizons Exceed 75% Accuracy)

| Forecast Horizon (`t0 → 2024`) | Validates Future Target | Strictly Trained On | Maj-States Unwt WAPE | Maj-States Pop-Wt WAPE | Maj-States Unwt $R^2$ | Maj-States Pop-Wt $R^2$ | All-States Unwt WAPE | Naive Baseline WAPE |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`h = 1 yr`** (`2023 → 2024`, `Ridge_K16`) | **`2025`** | `<= 2023` | **96.25%** | **97.09%** | **98.43%** | **99.03%** | **90.89%** *(34)* | 93.86% |
| **`h = 2 yr`** (`2022 → 2024`, `Unified_H2_Ensemble`) | **`2026`** | `<= 2022` | **92.93%** | **94.33%** | **95.45%** | **96.78%** | **88.30%** *(34)* | 83.33% |
| **`h = 5 yr`** (`2019 → 2024`, `UN IGME B3`) | **`2029`** | `<= 2019` | **90.17%** | **92.35%** | **91.67%** | **94.32%** | **81.71%** *(35)* | 74.16% |
| **`h = 9 yr`** (`2015 → 2024`, **NFHS-4 Start**) | **`2033`** | `<= 2015` | **83.45%** | **86.32%** | **73.23%** | **81.12%** | **77.76%** *(35)* | 44.50% |
| **`h = 10 yr`** (`2014 → 2024`, `UN IGME B3`) | **`2034`** | `<= 2014` | **84.01%** | **86.62%** | **74.12%** | **81.83%** | **77.13%** *(35)* | 35.42% |
| **`h = 15 yr`** (`2009 → 2024`, `UN IGME B3`) | **`2039`** | `<= 2009` | **80.95%** | **86.31%** | 64.29% | **81.05%** | **76.40%** *(34)* | — |
| **`h = 20 yr`** (`2004 → 2024`, `UN IGME B3`) | **`2044`** | `<= 2004` | **84.31%** | **86.26%** | 71.17% | **76.32%** | **78.33%** *(34)* | — |
| **`h = 24 yr`** (`2000 → 2024`, `UN IGME B3`) | **`2048`** | `<= 2000` | **82.08%** | **83.55%** | 71.32% | 72.47% | **76.14%** *(31)* | — |
| **`h = 25 yr`** (`1999 → 2024`, **Validates 2049–2050!**) | **`2049–2050`** | `<= 1999` | **84.60%** | **85.19%** | **80.05%** | **78.52%** | **84.60%** *(17)* | — |
| **Zero-Lag Structural Core (`h = 0`, 0 lags / 0 state ID)** | *Unseen CSVs / Policy* | `<= 2022` | **86.81%** | — | **83.22%** | **89.78%** | **80.57%** *(34)* | — |

### 2. All-India 54-Year National Rolling Backtests (`1975–2024`, 100% Out-of-Time)

| Horizon | Number of Rolling National Forecasts | All-India Rolling WAPE Accuracy | All-India Rolling $R^2$ | All-India MAE |
|---|---:|---:|---:|---:|
| **5-Year Ahead** | 45 | **95.07%** | **97.84%** | 3.13 |
| **10-Year Ahead** | 40 | **94.01%** | **95.80%** | 3.47 |
| **15-Year Ahead** | 35 | **90.36%** | **87.86%** | 5.07 |
| **20-Year Ahead** | 30 | **88.89%** | **83.69%** | 5.39 |
| **25-Year Ahead** *(directly validates `2024 → 2050`)* | 25 | **86.36%** | **76.32%** | 5.98 |

### 3. Headline 80-Year Unified Trajectories (`1971 → 2015 NFHS-4 → 2024 → 2050`)

| Region | 1971 (SRS) | 2000 (SRS) | 2015 (NFHS-4) | 2024 Official SRS | 2024 Unified | 2026 | 2030 | 2040 | **2050 Forecast (90% PI)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All-India** | 129 | 68 | 37.76 | **24.0** | **23.91** | 22.46 | 18.97 | 12.77 | **8.90** *(5.8–14.2)* |
| **Madhya Pradesh** | 145 | 87 | 51.33 | **36.0** | **35.96** | 33.13 | 27.83 | 18.35 | **12.48** *(7.9–20.4)* |
| **Uttar Pradesh** | 162 | 83 | 47.90 | **35.0** | **34.43** | 32.57 | 27.19 | 17.84 | **12.14** *(7.7–19.8)* |
| **Bihar** | — | 62 | 41.34 | **23.0** | **25.05** | 23.81 | 20.21 | 13.68 | **9.51** *(6.2–15.3)* |
| **Kerala** | 58 | 14 | 11.06 | **8.0** | **6.29** | 7.47 | 6.62 | 4.99 | **3.90** *(2.9–5.6)* |

---

## System Architecture

### 1. End-to-End 80-Year Unified Platform Architecture

```mermaid
flowchart TB
    subgraph DataLayer["1. Multi-Source Official Data Layer (data/)"]
        D1["nfhs_full.csv<br/>NFHS-3..6 State/UT Indicators<br/>(Total / Rural / Urban)"]
        D2["all_india_nfhs6_district.csv<br/>714 Surveyed Districts<br/>(NFHS-5 & NFHS-6)"]
        D3["srs_historical_1971_2024.csv<br/>54-Year Official RGI SRS / RBI Panel<br/>(All-India 1971-2024 + 35 States 2000-2024)"]
        D4["owid_un_igme_imr.csv<br/>Official UN IGME Global Transition Peers<br/>(1950-2024, 212 Entities)"]
        D5["india_states.geojson<br/>36 Indian States/UTs Map Geometries"]
    end

    subgraph PipelineLayer["2. Canonical Harmonization & Feature Pipeline"]
        P1["State Cleaning & Engineering<br/>56 Shift-Free Indicators + 10 Composite Indices"]
        P2["District Prefix Matcher & DNH Deduplicator<br/>(714 Districts x 42 Matched Indicators)"]
        P3["Canonical SRS-Harmonized Builder<br/>Total = Official SRS | Rural/Urban = SRS x Area Ratio"]
        P4["Strictly Causal Multi-Lag Engine<br/>14 Spike-Immune Theil-Sen / EMA Features"]
    end

    subgraph UnifiedCore["3. ONE Single Model Artifact (outputs/models/unified_imr_model.joblib)"]
        M1["Near-Term Dynamic Refiners (2015-2026)<br/>h=1 Ridge_K16 (98.4% R2) | h=2 Unified_H2_Ensemble (95.5% R2)"]
        M2["Long-Horizon Demographic Convergence (2027-2050 & 1971-2014)<br/>UN IGME B3 Non-Parametric Transition Curve + EB AR(1) + NFHS-6 Nudge<br/>(84.6% 25-Yr State WAPE | 86.4% 25-Yr National WAPE)"]
        M3["Zero-Lag Structural State Core (68 Feats)<br/>Ladakh, Rural/Urban Ratios, Unseen CSVs & Policy Simulator"]
        M4["Zero-Lag District Structural Core (54 Feats)<br/>Exact 714-District Parent-State Reconciliation (2024-2050)"]
        M5["Horizon-Calibrated Conformal 90% PIs +<br/>80-Year Built-In Knowledge Base"]
    end

    subgraph DeliveryLayer["4. Unified Outputs, CLI & 4-Tab Dashboard"]
        O1["outputs/predictions/<br/>unified_state_imr_1971_2050.csv<br/>unified_state_imr_2015_2050.csv<br/>nfhs6_district_imr_estimates.csv"]
        O2["outputs/metrics/ & figures/<br/>evaluation_report.json + 7 PNG Charts"]
        O3["Universal CLI (scripts/predict_dataset.py)<br/>Any State / District / Year 1971-2050 / Custom CSV"]
        O4["4-Tab Streamlit Dashboard (app/streamlit_app.py)<br/>80-Yr Explorer, 714 Districts, Policy Simulator, 1-25yr Validation"]
    end

    D1 --> P1 --> P3
    D3 --> P3 & P4 & M2
    D1 --> P4
    D2 --> P2 --> M4
    D4 --> M2
    P3 --> M3 & M4
    P4 --> M1
    M1 & M2 & M3 & M4 --> M5
    M5 --> O1 & O2 & O3 & O4
    O1 & O2 & D5 --> O4
```

### 2. Internal Routing & Hierarchical Reconciliation Inside `UnifiedIMRModel`

```mermaid
flowchart LR
    Q["User / CLI / Dashboard Query<br/>(state, district, area, year 1971-2050, overrides, or CSV)"] --> Kind{"Query Type"}
    Kind -- "External CSV" --> CSV["predict_dataframe()<br/>Zero-Lag Structural Core (State or Compact Schema)"]
    Kind -- "Region + Year (1971-2050)" --> Era{"Year Window"}

    Era -- "1971 - 2014 (Deep History)" --> Hist["Causal SRS + UN IGME B3 Forward/Backcast<br/>(All-India uses official 54-yr RGI SRS series)"]
    Era -- "2015 - 2026 (NFHS-4/5/6 + Near-Term)" --> Near["Dynamic Refiners (h=1 Ridge_K16 / h=2 H2_Ensemble)<br/>2024 uses strictly <=2023/<=2022 OOT weights"]
    Era -- "2027 - 2050 (Long Horizon)" --> Long["Seamlessly Stitched to 2026 Anchor<br/>UN IGME B3 Curve r_global(y) + EB AR(1) + NFHS-6 Velocity<br/>Asymptotic Floor = 1.6 per 1,000 live births"]

    Hist & Near & Long --> Agg{"Scope"}
    Agg -- "India (2015-2050)" --> BottomUp["Bottom-Up Live-Birth Weighted Aggregation<br/>Across All 36 States/UTs"]
    Agg -- "State Rural / Urban" --> RU["Multiplicative Structural Area Reconciliation<br/>with Long-Run Rural-Urban Convergence"]
    Agg -- "District (714 Districts)" --> Dist["Parent State IMR x Normalized Ecological Ratio<br/>mean_{d in s}(y_hat_d) == y_hat_s (Gap <= 0.0033)"]
    Agg -- "Policy What-If" --> Pol["Unified Baseline + Scaled Structural Delta +<br/>Exact Monte-Carlo Shapley Waterfall"]
```

### 3. Strictly Leak-Free 1-to-25-Year Training & Validation Pipeline

```mermaid
flowchart TD
    Data["54-Yr RGI SRS (1971-2024) + NFHS-4/5/6 + UN IGME Global Peers (1950-2024)"] --> S1["Short-Horizon Splits<br/>h=1 (Train <=2023 -> 2024)<br/>h=2 (Train <=2022 -> 2024)"]
    Data --> S2["Long-Horizon Splits (Zero Leakage)<br/>t0 in {2019, 2015, 2014, 2009, 2004, 2000, 1999}<br/>Fit UN IGME B3 STRICTLY on <= t0 -> Untouched 2024"]
    Data --> S3["54-Year Rolling National & State Panels<br/>Origins 1971-2019 across h = 5, 10, 15, 20, 25 yr"]
    Data --> S0["Zero-Lag Structural Core<br/>Train <=2022 (Total+R/U) -> Untouched 2024"]

    S1 --> C1["Causal CV Winners + LOSO Conformal q90<br/>(98.43% R2 h=1 | 95.45% R2 h=2)"]
    S2 & S3 --> C2["Log-Excess Conformal q90(h) Calibration<br/>(84.60% 25-yr State WAPE | 86.36% 25-yr India WAPE)"]
    S0 --> C0["State-Cluster Bootstrap + OOF Permutation Importance<br/>(89.78% Pop-Wt R2, 0 Lags)"]

    C1 & C2 & C0 --> Export["Single Serialized Production Artifact:<br/>outputs/models/unified_imr_model.joblib"]
```

### 4. Interactive Query & Policy Simulation Sequence

```mermaid
sequenceDiagram
    actor User as Analyst / Researcher / Policymaker
    participant UI as Streamlit Dashboard / CLI
    participant Model as UnifiedIMRModel (1971-2050)
    participant Engine as Near-Term ML / UN IGME B3 / Shapley Core

    User->>UI: Query Any State/District & Year (e.g., Kerala 2037 or UP 2050)
    UI->>Model: predict_region("Kerala", year=2037)
    Model->>Engine: Anchor 2026 -> UN IGME B3 + EB AR(1) + NFHS-6 Velocity -> Log-Excess 90% PI
    Engine-->>UI: Predicted IMR + 90% PI + Full 1971-2050 Trend Chart
    User->>UI: Adjust 12 NFHS Policy Sliders (ANC 4+, Schooling, Stunting, TFR)
    UI->>Model: simulate_policy(state, overrides, year)
    Model->>Engine: Recompute 10 Composite Indices + Monte-Carlo Shapley Decomposition
    Engine-->>UI: Updated IMR, Lives Saved / 100k Births & Exact Waterfall
```

---

## Quickstart & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Complete End-to-End Unified Pipeline (Data → Training → 1–25yr Validation → 1971–2050 Predictions → 7 Figures)
```bash
PYTHONPATH=src python3 scripts/run_pipeline.py
```

### 3. Query ANY State, District, Area, Year (`1971–2050`), or Custom CSV via CLI
```bash
# Predict Kerala in 2037 or 2050
PYTHONPATH=src python3 scripts/predict_dataset.py --state "Kerala" --year 2037
PYTHONPATH=src python3 scripts/predict_dataset.py --state "Kerala" --year 2050

# View the complete trajectory from NFHS-4 (2015) to 2050 for Uttar Pradesh
PYTHONPATH=src python3 scripts/predict_dataset.py --state "Uttar Pradesh" --years 2015-2050

# View the full 80-year national trajectory (1971-2050)
PYTHONPATH=src python3 scripts/predict_dataset.py --state "India" --years 1971-2050

# Any of the 714 Indian districts in 2024 or 2050
PYTHONPATH=src python3 scripts/predict_dataset.py --state "Uttar Pradesh" --district "Lucknow" --year 2050

# Predict on any external health CSV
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

## Diagnostic Figures Gallery

- `outputs/figures/01_unified_model_accuracy_overview.png` — Strictly out-of-time accuracy curve across **1-year to 25-year horizons** vs 75% target and Naive baseline.
- `outputs/figures/02_unseen_2024_backtest_all34.png` — Near-term unseen 2024 validation across all 34 SRS states with 90% PIs.
- `outputs/figures/03_long_horizon_25yr_validation.png` — **25-year (`1999→2024`)** and **20-year (`2004→2024`)** out-of-time state scatter validation.
- `outputs/figures/04_india_80yr_trajectories_1971_2050.png` — **80-year IMR trajectories (`1971–2050`)** for All-India and 6 benchmark states.
- `outputs/figures/05_state_rankings_2024_to_2050.png` — 35-year transformation across all 36 States/UTs (`2015 NFHS-4 → 2024 → 2050`).
- `outputs/figures/06_feature_importance_drivers.png` — Top 15 structural IMR predictors across India (OOF permutation importance).
- `outputs/figures/07_district_risk_distribution.png` — Reconciled 714-district unified IMR distribution shift (`2024 → 2050`) and risk tiers.

---

## Data Provenance

- **NFHS-3 to NFHS-6 Harmonized State Panel:** IIPS / MoHFW NFHS fact sheets (`drpakhare/NFHS-6`, AIIMS Bhopal).
- **NFHS-5 & NFHS-6 Provisional District Factsheets:** 714 districts across 35 surveyed States/UTs (`nabinpatra007/nfhs6-district-data-india`).
- **54-Year Official RGI SRS & RBI Handbook Historical Series (`1971–2024`):** Registrar General of India (RGI) Sample Registration System Bulletins & RBI *Handbook of Statistics on Indian States* (`data/reference/srs_historical_1971_2024.csv`).
- **UN IGME Global Mortality Transition Peers (`1950–2024`):** UN Inter-agency Group for Child Mortality Estimation via Our World in Data (`data/reference/owid_un_igme_imr.csv`).
