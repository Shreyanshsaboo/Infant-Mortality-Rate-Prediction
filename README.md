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
│   ├── metrics/                      # evaluation_report.json, model comparisons, PD curves
│   ├── models/                       # fusion_imr_model.joblib, state_imr_model.joblib, state_u5mr_model.joblib, district_imr_model.joblib
│   └── predictions/                  # nfhs6_fusion_imr_forecasts.csv, nfhs6_state_imr_predictions.csv, nfhs6_district_imr_estimates.csv
├── scripts/
│   ├── download_data.py              # Fetches raw NFHS-6 datasets & writes SRS benchmark/panel CSVs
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
- **Ecological District Inference**: Official NFHS fact sheets do not publish district-level IMR or TFR. District estimates use a state-trained model over 36 overlapping indicators and carry `data_reliability` flags (`High`/`Medium`/`Low`).
