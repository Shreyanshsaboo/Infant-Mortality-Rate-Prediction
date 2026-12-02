# NFHS-6 Infant Mortality Rate (IMR) Predictor & Policy Analytics Platform

A ground-up, leakage-free machine learning and interactive policy analytics platform built on India's newly released **National Family Health Survey-6 (NFHS-6, 2023–24)** state and district datasets combined with official **Sample Registration System (SRS 2015–2024)** vital registration statistics.

## Why This Project Exists

In the official **NFHS-6 (2023–24)** national, state/UT, and district fact sheets (released May 29, 2026 by MoHFW / IIPS Mumbai), direct child mortality headline indicators—including **Infant Mortality Rate (IMR)** and **Under-Five Mortality Rate (U5MR)**—were omitted from the published fact-sheet tables, while 50+ maternal care, immunization, child nutrition, fertility, and socio-demographic indicators were released.

Following the **UN-IGME / WHO multi-source estimation paradigm**, this platform implements a **Dual-Track ML Architecture**:
1. **Track 2 — General-Purpose Pure-NFHS Structural ML + `predict_dataset.py` (`Zero SRS`, `Zero Lags` — Works on Any NFHS-Style Dataset)**: Learns across **56 shift-free harmonized NFHS-4/5 indicators + 10 domain composite indices + 2 strata flags (68 features)** to predict unpublished NFHS-6 IMR & U5MR across 35 States/UTs (*Manipur excluded*), estimate **714 district IMRs**, and power live Shapley policy simulations and universal CSV prediction via `scripts/predict_dataset.py`.
2. **Track 1 — Multi-Source NFHS-6 + Pre-Target SRS Dynamic Forecaster**: Fuses NFHS covariates with 14 strictly pre-target official SRS IMR vital registration lags & Theil-Sen trajectory features (`2015–2023 → unseen 2024`, selected strictly by causal `<= 2023` rolling CV).

---

## Key Verified Accuracy Metrics

### Pure-NFHS Structural Model (`PureNFHS_SuperEnsemble`) — Tested Directly on Untouched NFHS-5 IMR (Zero SRS / Zero Lags)
Trained strictly on **NFHS-4**, tested forward on **NFHS-5 (`2019–21`) IMR** (`predict_dataset.py --round NFHS-5 --model-type nfhs4_temporal`):

| NFHS-5 Test Metric (`PureNFHS_SuperEnsemble`) | All 35 States/UTs | 22 Bigger States (>97% Pop.) | Population-Weighted (All 35) |
|---|---:|---:|---:|
| **WAPE Accuracy** (`100% − Σ\|y−ŷ\|/Σy`) | **83.20%** | **89.08%** | **90.40%** |
| **Variance Explained (`R²`)** | **78.06%** | **85.92%** | **90.68%** |
| **Mean Absolute Error (`MAE`)** | **4.38** | **3.31** | **3.22** |
| **Rank Accuracy (Spearman `ρ`)** | **87.74%** | **88.79%** | — |

- **External Unseen NFHS-6 Check vs Official SRS (2023–24)** *(34 States, zero SRS in training)*: **Pearson `r = 0.8375`**, **Spearman `ρ = 0.8033`**, **All-India NFHS-6 Predicted IMR = `28.44`**, **U5MR = `36.06`**.
- **Pre-NFHS-5 Multi-Source LOSO Benchmark (`BayesianRidge_K12`, `NFHS-4 IMR + SRS 2015–2018 + NFHS-5 Covariates`)**: **`92.21%` Pop-Weighted WAPE (`R² = 91.61%`)** and **`88.99%` Major-22 Unweighted WAPE (`R² = 84.13%`, `MAE = 3.34`, Spearman `ρ = 91.67%`)** vs unchanged NFHS-4 baseline (`80.63%` WAPE, `45.46%` `R²`).
- **Why Pure-NFHS Caps Below 95% on Raw NFHS-5 IMR**: Measuring India's own official vital registration (`SRS 2016–2020`) against **NFHS-5 IMR** for the exact same years yields only `74.47%` WAPE / `54.01%` `R²` (`83.96%` WAPE / `67.55%` `R²` on Major-22) due to NFHS household sampling variance in tiny UTs (e.g., Lakshadweep `19 → 0.01`, Puducherry `16 → 2.92`, Tripura `27 → 37.56`). Our zero-leakage Pure-NFHS model already outperforms cross-survey SRS consistency without using mortality targets (U5MR/NNMR) as inputs.

### Track 1: Multi-Source Fusion Forecaster (`Ridge_K16`, Selected Strictly via Causal `2021–2023` Rolling CV)
Trained strictly on `2018–2023` (`n = 213` total panel rows across `2018–2024`), model selected purely on `<= 2023` expanding rolling CV without peeking at 2024, and tested on completely unseen `2024` across the 22 Bigger States (>97% of India's population):

| Accuracy Metric | `Ridge_K16` (Selected Winner) | `NFHS6_SRS_Fusion_Ensemble` | `LagOnly_AR2` Baseline | `Naive_Persistence` Baseline |
|---|---:|---:|---:|---:|
| **Unweighted Variance Explained (`R²`)** | **98.43%** | 98.61% | 97.46% | 96.49% |
| **Population-Weighted `R²`** | **99.03%** | 99.12% | 98.84% | 97.58% |
| **Unweighted WAPE Accuracy** (`100% − Σ\|y−ŷ\|/Σy`) | **96.25%** | 96.51% | 95.60% | 93.86% |
| **Population-Weighted WAPE Accuracy** | **97.09%** | 97.20% | 97.24% | 95.16% |
| **Within ±3 / ±5 IMR Points** | **100.00% / 100.00%** | 100.00% / 100.00% | 95.45% / 100.00% | 100.00% / 100.00% |
| **Rank Accuracy (Spearman `ρ`)** | **98.53%** | 99.09% | 99.32% | 98.92% |
| **Within ±1 Risk Tier** | **100.00%** | 100.00% | 100.00% | 100.00% |
| **Mean Absolute Error (Unweighted / Pop-Wt)** | **0.78 / 0.67** | 0.72 / 0.65 | 0.91 / 0.64 | 1.27 / 1.12 |

- **India 2025 Pop-Weighted Forward IMR Forecast (Track 1)**: **22.08** per 1,000 live births.

### Other Track 2 Pure-NFHS Bundles
- **State U5MR (`Huber_Lin`)**: Temporal NFHS-5 Total `R² = 79.72%`, GroupKFold Total `R² = 68.11%`.
- **District-Compatible IMR (`ElasticNet_Sqrt`, 714 Districts, 42 overlapping indicators + indices)**: Temporal NFHS-5 Total `R² = 73.27%`, GroupKFold Total `R² = 66.14%`.

---

## System Architecture

### 1. End-to-End Platform Architecture

```mermaid
flowchart TB
    subgraph DATA["1. Data & Reference Layer"]
        R1["nfhs_full.csv (NFHS-3..6 State/UT)"]
        R2["all_india_nfhs6_district.csv (714 Districts)"]
        R3["india_states.geojson (36 Geometries)"]
        R4["srs_panel_2015_2024.csv (RGI SRS 2015-2024)"]
        R5["srs_imr_reference.csv (External 2023-24)"]
    end

    subgraph PIPE["2. Data Pipeline Layer (data_pipeline.py + config.py)"]
        P1["build_state_panel: 56 shift-free base + 10 indices + 2 strata"]
        P2["build_district_datasets: block_id parsing + 42 prefix maps"]
        P3["build_multisource_fusion_panel: causal 2018-2024 lags + 2025 frame"]
    end

    subgraph ML["3. Dual-Track Leakage-Free ML Engine (modeling.py)"]
        T2["Track 2 Pure-NFHS Models (PureNFHS_SuperEnsemble, Huber_Lin, ElasticNet_Sqrt)"]
        T1["Track 1 Causal Fusion Forecaster (Ridge_K16 via <=2023 Rolling CV)"]
        N5B["evaluate_nfhs5_imr_test (NFHS-4->5 & Pre-NFHS-5 LOSO Benchmarks)"]
        UQ["State-Cluster Bootstrap + Conformal 90% PIs + Monte-Carlo Shapley"]
    end

    subgraph OUT["4. Outputs & Visualization (inference.py + reporting.py)"]
        O1["outputs/models/*.joblib (5 Serialized Bundles)"]
        O2["outputs/predictions/*.csv (States, 714 Districts, 2025 Forecasts)"]
        O3["outputs/metrics/*.csv & evaluation_report.json"]
        O4["outputs/figures/*.png (7 Diagnostic Charts)"]
    end

    subgraph APP["5. Delivery Interfaces"]
        UI["app/streamlit_app.py (4-Tab Analytics & Policy Simulator)"]
        CLI["scripts/predict_dataset.py (Universal CSV Predictor & Evaluator)"]
    end

    R1 --> P1
    R2 --> P2
    P1 --> P3
    R4 --> P3
    P1 --> T2
    P1 --> N5B
    R4 --> N5B
    P3 --> T1
    T2 --> UQ
    T1 --> UQ
    UQ --> O1
    P1 & P2 & O1 --> O2
    R5 -. "Post-hoc external check only" .-> O3
    N5B --> O3
    O2 & O3 --> O4
    R3 & O1 & O2 & O3 --> UI
    O1 --> CLI
```

### 2. Track 2 — General-Purpose Pure-NFHS Pipeline (Zero SRS / Zero Lags)

```mermaid
flowchart LR
    IN["Any NFHS-Style CSV (State, District, or Custom Tabular Data)"]
    FE["add_engineered_features: 56 shift-free indicators + 10 domain indices + is_rural/is_urban (68 features)"]
    WT["WeightedTargetModel (SimpleImputer median -> StandardScaler -> log1p / sqrt / linear)"]

    subgraph ENS["PureNFHS_SuperEnsemble (sample_weight = log1p pop + 0.5)"]
        M1["Ridge alpha=30 (log1p, w=0.35)"]
        M2["Ridge alpha=30 (sqrt, w=0.20)"]
        M3["ElasticNet a=0.08 (sqrt, w=0.25)"]
        M4["HuberRegressor a=15 (linear, w=0.20)"]
    end

    VAL["Strict Validation: NFHS-4 -> Untouched NFHS-5 IMR + 5-Fold State GroupKFold"]
    INF["Predictions + 90% Conformal/Bootstrap Intervals + Shapley Risk Drivers"]

    IN --> FE --> WT --> ENS
    M1 & M2 & M3 & M4 --> INF
    ENS --> VAL
```

### 3. Track 1 — Causal Multi-Source NFHS + SRS Dynamic Forecaster

```mermaid
flowchart LR
    SRS["Pre-Target SRS History (y_{t-5}..y_{t-1}, strictly < year t)"]
    TS["14 Spike-Immune Features (Lags 1-3, Median-3, EMA-3, Linear & Log Theil-Sen)"]
    NF["16 Causal NFHS Indicators (2018->NFHS-4, 2019-22->NFHS-5, 2023-25->NFHS-6)"]
    CV["Strictly Causal <=2023 Expanding Rolling CV Model Selection (Zero 2024 Peeking)"]
    MOD["SelectKBest(k=16) + Birth-Weighted Ridge_K16"]
    TEST["Untouched 2024 Backtest (98.43% R2, 96.25% WAPE, 100% Within +-3) + LOSO Split-Conformal 90% PIs"]
    FC["Forward 2025 State & All-India IMR Forecasts"]

    SRS --> TS --> CV
    NF --> CV --> MOD --> TEST --> FC
```

### 4. Interactive Dashboard & Live Policy Simulation Flow

```mermaid
sequenceDiagram
    actor User
    participant UI as "Streamlit 4-Tab UI (streamlit_app.py)"
    participant PIPE as "add_engineered_features (data_pipeline.py)"
    participant MOD as "state_imr_model.joblib + inference"

    User->>UI: Open Dashboard (Tabs 1, 2, 3, 4)
    UI-->>User: Tab 1: Choropleth Map & Track 1 2025 Forecasts
    UI-->>User: Tab 2: 714-District Risk Explorer & Hotspots
    UI-->>User: Tab 4: Benchmarks, Feature Importance, NFHS-5 IMR Test
    User->>UI: Adjust 12 Policy Sliders in Tab 3 Simulator
    UI->>PIPE: Recompute 10 composite domain indices from slider deltas
    PIPE-->>UI: Updated 68-feature vector
    UI->>MOD: predict_with_intervals + compute_local_attributions (Shapley)
    MOD-->>UI: Delta IMR, 90% Prediction Interval, Waterfall Drivers
    UI-->>User: Render Projected IMR & Policy Attribution Chart
```

### Architecture Component & Leakage Safeguards

| Layer | Module | Core Responsibility | Leakage & Quality Safeguards |
|---|---|---|---|
| **Config & Schemas** | `src/imr_predictor/config.py` | 56 shift-free NFHS indicators, 10 composite indices, 42 district prefix maps, 14 Track 1 SRS lags, 12 policy levers | Excludes U5MR/NNMR mortality targets and 7 high-covariate-shift artifacts (`>1.3–6.3 SD` blood sugar/BP/bank shifts) |
| **Data Ingestion** | `src/imr_predictor/data_pipeline.py` | Harmonized state builder (`n=357`), UT block-ID district parser (`n=714`), causal multi-source fusion panel (`n=213` + `34` 2025 rows) | Deduplicates Dadra & Nagar Haveli UT aggregate block; enforces `hy < target_yr` strictly for all SRS lags |
| **ML Engine** | `src/imr_predictor/modeling.py` | Track 2 `PureNFHS_SuperEnsemble` / `WeightedTargetModel`, Track 1 causal CV `Ridge_K16`, NFHS-5 benchmark, bootstrap + conformal PIs, Shapley | Imputation & scaling strictly inside `Pipeline`; excludes `India` aggregate rows; `<=2023` rolling CV picks Track 1 winner with zero 2024 peeking |
| **Inference & Reports** | `src/imr_predictor/inference.py` & `reporting.py` | Generates CSV predictions, `evaluation_report.json`, NFHS-5 benchmark CSVs, and 7 PNG figures | Official `srs_imr_reference.csv` strictly post-hoc for Track 2 external validation |
| **Delivery** | `scripts/predict_dataset.py` & `app/streamlit_app.py` | Universal any-CSV IMR CLI predictor/evaluator + 4-tab Streamlit/Plotly dashboard & Policy Simulator | Auto-detects long vs. wide CSVs, imputes missing indicators, recomputes composite indices live |

---

## Project Structure

```text
ml-1/
├── app/
│   └── streamlit_app.py              # 4-tab Streamlit + Plotly dashboard & Policy Simulator
├── data/
│   ├── raw/                          # NFHS-3..6 state CSV, GeoJSON, NFHS-6 district CSV
│   ├── processed/                    # State panel, wide district tables, multi-source fusion panel
│   └── reference/                    # srs_imr_reference.csv & srs_panel_2015_2024.csv
├── outputs/
│   ├── figures/                      # 7 publication-grade PNG diagnostics & backtest charts
│   ├── metrics/                      # evaluation_report.json, NFHS-5 benchmarks, model comparisons, PD curves
│   ├── models/                       # fusion_imr_model, state_imr_model, state_imr_nfhs4_temporal_model, state_u5mr_model, district_imr_model
│   └── predictions/                  # nfhs6_fusion_imr_forecasts.csv, nfhs6_state_imr_predictions.csv, nfhs6_district_imr_estimates.csv
├── scripts/
│   ├── download_data.py              # Fetches raw NFHS-6 datasets & writes SRS benchmark/panel CSVs
│   ├── predict_dataset.py            # Universal CLI to predict & evaluate IMR on any NFHS-style CSV
│   └── run_pipeline.py               # End-to-end Track 1 + Track 2 data, modeling, inference & figure pipeline
├── src/imr_predictor/
│   ├── config.py                     # Canonical features, district prefix maps, policy levers
│   ├── data_pipeline.py              # State, district, and causal multi-source fusion builders
│   ├── modeling.py                   # Track 1 Fusion Forecaster + Track 2 Structural Models + Shapley
│   ├── inference.py                  # 2025 forecasts, state/district predictions, evaluation report
│   └── reporting.py                  # Matplotlib/Seaborn visualization suite (7 charts)
├── tests/
│   ├── test_pipeline.py
│   └── test_modeling_and_inference.py
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart

```bash
cd /Users/shreyanshsaboo/PROJECTS/ml-1

# 1. Install dependencies (if not already present)
pip install -r requirements.txt

# 2. Download NFHS-6 datasets & build SRS reference tables (optional if data/raw is populated)
python3 scripts/download_data.py

# 3. Run full Track 1 + Track 2 pipeline
MPLCONFIGDIR=/tmp/mplconfig OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python3 scripts/run_pipeline.py

# 4. Run automated verification suite
MPLCONFIGDIR=/tmp/mplconfig PYTHONPATH=src pytest -v

# 5. Predict IMR on ANY NFHS-style or tabular health CSV (evaluates accuracy automatically if ground-truth IMR exists)
PYTHONPATH=src python3 scripts/predict_dataset.py --input data/raw/nfhs_full.csv --round NFHS-5 --area Total --model-type nfhs4_temporal

# 6. Launch interactive Streamlit analytics & Policy Simulator
PYTHONPATH=src streamlit run app/streamlit_app.py
```

---

## Data Sources & Methodological Caveats

### Data Sources
- **NFHS-3 to NFHS-6 Harmonized State/UT Compilation**: AIIMS Bhopal *NFHS India Explorer* ([`drpakhare/NFHS-6`](https://github.com/drpakhare/NFHS-6)), compiled from official IIPS/MoHFW fact sheets.
- **NFHS-6 Provisional District-Level Dataset**: [`nabinpatra007/nfhs6-district-data-india`](https://github.com/nabinpatra007/nfhs6-district-data-india), parsed from official IIPS provisional NFHS-6 State/District Fact Sheet PDFs.
- **Official Vital Registration (SRS Bulletins 2015–2024)**: Office of the Registrar General & Census Commissioner, India (`censusindia.gov.in`, Economic Survey `indiabudget.gov.in`, PIB, RBI).

### Caveats & Limitations
- **Omission of Direct NFHS-6 IMR**: Because IIPS omitted IMR/U5MR from NFHS-6 fact sheets, Track 2 projects IMR from NFHS health covariates while Track 1 fuses NFHS-6 covariates with strictly prior SRS vital statistics.
- **Manipur Exclusion**: NFHS-6 fieldwork was not conducted in Manipur; Manipur is omitted from NFHS-6 predictions and left unshaded on the choropleth map.
- **Ecological District Inference**: Official NFHS fact sheets do not publish district-level IMR or TFR. District estimates use a state-trained model over 42 overlapping indicators + composite indices and carry `data_reliability` flags (`High`/`Medium`/`Low`).
