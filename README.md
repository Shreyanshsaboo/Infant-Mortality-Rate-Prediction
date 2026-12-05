# Unified Indian Child Mortality Platform (v7.0.0, 1971-2050)

**A peer-review-grade, strictly leak-free demographic and machine learning platform for coherent Neonatal (NMR), Infant (IMR), and Under-5 (U5MR) mortality estimation, 1971-2050 forecasting, official UN SDG Target 3.2 tracking, Fay-Herriot 714-district mapping, and uncertainty-aware policy simulation across India.**

![80-Year Indian Infant Mortality Rate Trajectory (1971-2050)](outputs/figures/04_india_80yr_trajectories_1971_2050.png)

---

## Key Capabilities & v7.0.0 Scientific Standards

1. **Coherent Multi-Outcome Mortality (`0 < NMR < IMR < U5MR`) & True UN SDG Target 3.2:** Tracks Neonatal Mortality (`0-28` days), Post-Neonatal Mortality (`1-11` months), Infant Mortality (`0-11` months), and Under-5 Mortality (`0-59` months) coherently across every state, district, year (1971-2050), and policy simulation. Explicitly distinguishes official **UN SDG Target 3.2 (`NMR <= 12` and `U5MR <= 25`)** from national IMR convergence milestones (`IMR <= 12`).
2. **Zero Look-Ahead & Strictly Out-of-Sample Temporal Conformal Calibration:** Enforces strict NFHS publication-year causality (`NFHS-3: 2007`, `NFHS-4: 2017`, `NFHS-5: 2021`, `NFHS-6: 2025`), zero manual CV tie-breakers, pre-cutoff B3 hyperparameter tuning (`<= 2019`), strictly out-of-sample expanding temporal conformal 90% PIs (**87.2% to 91.8%** coverage across 5-25 years), dynamic time-varying live-birth weights, and equicorrelated Monte Carlo national PIs (`rho = 0.377`).
3. **External AHS 284-District Ground-Truth Validation & Fay-Herriot Map:** Validated against official **Annual Health Survey (AHS 2012-13, `n = 284` unseen EAG+Assam districts)** achieving **82.39% WAPE** / **65.84% Spearman rho** (`50.33%` R2 anchored to AHS state means; mean within-state `rho = 0.432`), with Fay-Herriot shrinkage, Census 2011 population-weighted raking (max state gap `0.0033`), and an interactive 714-district India choropleth map.
4. **Confounder-Adjusted Policy Simulator, Bootstrap 90% CIs & NHM Budget Optimizer:** Orthogonalizes distal confounders (sanitation, clean fuel, birth registration) before regime-specific Anscombe `sqrt(IMR)` monotone Ridge estimation with `B = 200` state-cluster bootstrap 90% CIs, TFR birth-denominator accounting, Markdown + formatted 2-page PDF Executive Policy Briefs, and an illustrative NHM Budget Allocation Optimizer.
5. **Production Engineering & Single-Source-of-Truth Parity:** Decoupled versioned model bundle (`outputs/models/unified_v7/`), SHA-256 data provenance (`data/checksums.sha256`), FastAPI REST service (`app/api.py`), Docker + Docker Compose, GitHub Actions CI (`ruff`, `mypy`, `pytest`), and automated manuscript/README metric sync (`scripts/build_paper_assets.py`).

---

## Coherent National & State Outlook (1971 to 2050) and Official UN SDG Target 3.2

![Coherent All-India NMR/IMR/U5MR Scenarios & Official UN SDG 3.2 Countdown](outputs/figures/08_policy_scenarios_and_sdg_2050.png)

| Region | 1971 SRS | 2000 SRS | 2015 IMR | 2024 SRS / Model IMR | 2024 NMR / U5MR | 2050 IMR (90% PI) | UN SDG 3.2 NMR <= 12 (Base / Accel) | UN SDG 3.2 U5MR <= 25 (Base / Accel) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **India** | 129 | 68 | 36.4 | 24.0 / **25.0** | 16.5 / 31.1 | **8.5** (6.5 to 12.0) | 2031 / **2029** | 2028 / **2027** |
| **Madhya Pradesh** | 145 | 87 | 49.0 | 36.0 / **36.2** | 24.6 / 44.8 | **10.9** (6.9 to 18.0) | 2039 / **2036** | 2035 / **2033** |
| **Uttar Pradesh** | 162 | 83 | 45.9 | 35.0 / **34.5** | 23.9 / 41.5 | **11.1** (7.0 to 18.4) | 2039 / **2036** | 2035 / **2032** |
| **Bihar** | N/A | 62 | 38.0 | 23.0 / **24.3** | 17.5 / 28.9 | **9.4** (6.1 to 15.5) | 2033 / **2030** | 2026 / **2026** |
| **Kerala** | 58 | 14 | 10.5 | 8.0 / **6.4** | 4.7 / 7.7 | **3.4** (2.7 to 4.7) | Achieved (<=2024) / **Achieved (<=2024)** | Achieved (<=2024) / **Achieved (<=2024)** |

---

## Strictly Causal Out-of-Time Validation (Zero Look-Ahead, NFHS-5 Only for 2024)

![Strict Zero-Look-Ahead Accuracy Across 1-Year to 25-Year Horizons](outputs/figures/01_unified_model_accuracy_overview.png)

| Validation Track | Horizon / Cohort | Unweighted WAPE | Unweighted R2 | Pop-Weighted R2 | MAE | Notes |
|---|---|---:|---:|---:|---:|---|
| **Strict Causal h=1** | 2023 -> 2024 (Maj-22) | **95.98%** | **98.08%** | **99.19%** | **0.83** | NFHS-5 only, zero CV override (`Huber_K16`) |
| **Strict Causal All-34** | 2024 Combined (34 States) | **89.15%** | **89.88%** | **98.88%** | **1.88** | Perm `p = 0.0090`, Moran residual `p = 0.4043` |
| **Strict Causal h=2** | 2022 -> 2024 (Maj-22) | **91.70%** | **93.71%** | **94.14%** | **1.72** | NFHS-5 only recursive+direct rollout |
| **NFHS-4 9-Year** | 2015 -> 2024 (Maj-22) | **85.15%** | **77.39%** | **83.15%** | **3.08** | Pre-cutoff tuned state-space B3 |
| **25-Year State** | 1999 -> 2024 (Hist-15) | **75.51%** | **46.62%** | **65.92%** | **4.98** | Beats Constant ARR `-3.8%/yr` by `-17.1%` MAE (`p = 0.9720`) |
| **54-Yr Rolling State (25y)** | 1971-2024 (n=119) | **81.20%** | **75.51%** | **80.04%** | **6.05** | Strictly OOS 90% PI coverage `91.8%` |
| **54-Yr Rolling India (25y)** | 1975-2024 (n=25) | **91.26%** | **89.72%** | N/A | **3.83** | National 25-year rolling backtest |
| **Zero-Lag State Core** | 2024 All-34 / Maj-22 | **80.14% / 87.31%** | **75.29% / 82.70%** | **81.77%** | **3.44** | Clean non-proxy features (`OOF_Stacked_Structural_Ensemble`) |
| **Zero-Lag District Core** | 2024 All-34 / Maj-22 | **82.52% / 87.37%** | **82.31% / 84.72%** | **84.00%** | **3.02** | Spearman `rho = 91.92%` |
| **External AHS Districts** | AHS 2012-13 (n=284) | **82.39%** | **50.33%*** | N/A | **7.72*** | Spearman `rho = 65.84%`, within-state `rho = 0.432` (*AHS state-mean anchored) |
| **Coherent NMR / U5MR** | UN IGME India / NFHS-5 | **91.3% / 95.5%** | **94.9% / 99.0%** | N/A | **0.90 / 1.56** | NFHS-5 state NMR R2 `98.41%`, U5MR R2 `98.13%` |

---

## Companion Research Paper & Pseudoreplication-Free Findings

The complete auto-synchronized manuscript is available in **[`paper/manuscript.md`](paper/manuscript.md)**, Overleaf-ready **[`paper/manuscript.tex`](paper/manuscript.tex)** + **[`paper/generated_metrics.tex`](paper/generated_metrics.tex)** + **[`paper/references.bib`](paper/references.bib)**, and typeset **[`paper/manuscript.pdf`](paper/manuscript.pdf)**.

![Unique State-Wave Obstetric Regimes, 714-District Inequality Sensitivity, and Moran's I](outputs/figures/11_research_paper_mechanisms_and_inequality.png)

- **Unique State-Wave Panel (`n = 66`, 22 State Clusters):** Eliminating annual row pseudoreplication confirms the *Demographic Dividend Index* (`Schooling / TFR`) remains the strongest single correlate (`r = -0.818`), while Measles MCV1 exhibits a nominal wild-cluster-bootstrap Obstetric Transition interaction (`WCB p = 0.0352`). Under strict Benjamini-Hochberg FDR across 15 indicators, cross-wave interactions and first-difference contrasts are transparently reported as exploratory (`q > 0.05` with 22 state clusters).
- **714-District Inequality Sensitivity:** In 2024, **12.9%** of district variance lies within states; by 2050, between-state variance spans **79.7%** (empirical baseline `kappa = 0.00/yr`) to **91.8%** (fast convergence `kappa = 0.02/yr`).
- **Spatial White Noise Proof:** Official 2024 SRS IMR is strongly clustered geographically (Moran's `I = +0.3776`, `p = 0.0030`), while 2024 model residuals behave as spatial white noise (`I = +0.1079`, `p = 0.4043`).
- **National Policy Packages (Bootstrap 90% CIs):** Scaling all 12 levers to Kerala's NFHS-6 benchmark could avert **308,047 infant deaths/year** (90% CI: `204,173` to `393,783`, `351,028` including TFR birth-volume shifts).

---

## Quickstart: Dashboard, REST API, CLI, Docker & Full Pipeline

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the 5-Tab Interactive Dashboard (with 714-District Map, Budget Optimizer & PDF Briefs)
```bash
PYTHONPATH=src streamlit run app/streamlit_app.py
```

### 3. Launch the Production FastAPI REST Service
```bash
PYTHONPATH=src uvicorn app.api:app --host 0.0.0.0 --port 8000
# OpenAPI docs: http://localhost:8000/docs
# Endpoints: /health, /predict/state, /predict/district, /scenarios, /policy/simulate, /policy/recommend, /policy/optimize, /brief/{state}?format=pdf
```

### 4. Run via Docker Compose (API + Dashboard)
```bash
docker compose up --build
```

### 5. Universal Command-Line Interface (`scripts/predict_dataset.py`)
```bash
# Coherent NMR/IMR/U5MR query for any State/UT or District across 1971-2050
PYTHONPATH=src python scripts/predict_dataset.py --state "Uttar Pradesh" --year 2035
PYTHONPATH=src python scripts/predict_dataset.py --state "Uttar Pradesh" --district "Lucknow" --year 2024

# Official UN SDG Target 3.2 (NMR <= 12 & U5MR <= 25) countdown across India & 36 States/UTs
PYTHONPATH=src python scripts/predict_dataset.py --sdg-milestones

# Illustrative NHM Budget Allocation Optimizer (INR 250 Crore)
PYTHONPATH=src python scripts/predict_dataset.py --state "Uttar Pradesh" --optimize-budget 250

# Download formatted 2-page PDF Executive Policy Brief
PYTHONPATH=src python scripts/predict_dataset.py --state "Bihar" --brief-pdf --output outputs/bihar_policy_brief.pdf

# Score any external wide or long CSV with OOD & missingness diagnostics
PYTHONPATH=src python scripts/predict_dataset.py --input path/to/survey.csv --output outputs/predictions/custom.csv
```

### 6. Reproduce Everything End-to-End & Run Automated Verification Suite
```bash
PYTHONPATH=src python scripts/download_data.py --verify-only
PYTHONPATH=src python scripts/run_pipeline.py
PYTHONPATH=src python scripts/build_paper_assets.py
ruff check src scripts app tests
mypy src
PYTHONPATH=src pytest -v tests
```

---

## Repository Structure

```text
├── app/
│   ├── api.py                         # FastAPI REST API (8 typed endpoints + PDF brief streaming)
│   └── streamlit_app.py               # 5-tab interactive dashboard (714-district map, SDG 3.2, budget optimizer)
├── src/imr_predictor/
│   ├── config.py                      # Canonical features, dynamic births, SDG 3.2 & policy unit costs
│   ├── schemas.py                     # Fail-fast schema validators & SHA-256 checksum verifier
│   ├── data_pipeline.py               # Zero-look-ahead alignment, AHS & Census 2011 crosswalks
│   ├── modeling.py                    # Lean sklearn wrappers, conformal & Shapley helpers
│   ├── models/
│   │   ├── short_term.py              # Strict causal h=1 / h=2 refiners & pre-2024 OOS conformal PIs
│   │   ├── demographic.py             # Huber state-space B3 & CoherentMortalitySchedule (NMR/IMR/U5MR)
│   │   ├── structural.py              # Clean zero-lag cores, Fay-Herriot shrinkage & AHS validation
│   │   ├── policy.py                  # Confounder-adjusted Anscombe sqrt engine, B=200 boot & budget optimizer
│   │   └── unified.py                 # UnifiedIMRModel facade & decoupled v7 directory bundle IO
│   ├── training/
│   │   ├── backtest.py                # Pre-cutoff B3 tuning, expanding OOS conformal & dynamic ablations
│   │   └── trainer.py                 # End-to-end model training orchestrator
│   ├── reporting/
│   │   ├── figures.py                 # 11 dynamic publication-grade figures
│   │   └── policy_brief.py            # Markdown + formatted 2-page PDF policy brief generator
│   ├── inference.py                   # 80-year trajectories, 714-district tables & evaluation_report.json
│   └── research_analytics.py          # Unique-wave wild cluster bootstrap, BH-FDR, inequality sensitivity & Moran's I
├── scripts/
│   ├── download_data.py               # Verified data ingestion + SHA-256 provenance generator
│   ├── run_pipeline.py                # Full end-to-end pipeline orchestrator
│   ├── build_paper_assets.py          # Single-source-of-truth LaTeX/Markdown/PDF/README synchronizer
│   └── predict_dataset.py             # Universal CLI (queries, SDG 3.2, budget optimizer, PDF briefs, CSV)
├── paper/                             # Auto-synchronized manuscript.md, manuscript.tex, generated_metrics.tex, manuscript.pdf
├── outputs/models/unified_v7/         # Decoupled versioned artifact bundle (manifest.json + Parquet + estimators/)
├── tests/                             # End-to-end pipeline, training, API, Streamlit, parity & hygiene tests
├── Dockerfile & docker-compose.yml    # Containerized API + Dashboard deployment
└── .github/workflows/ci.yml           # Automated ruff + mypy + checksum + pytest CI workflow
```
