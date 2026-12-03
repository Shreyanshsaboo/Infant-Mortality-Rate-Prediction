# 🩺 India Infant Mortality Rate (IMR) Predictor (1971–2050)

**One simple, unified AI tool that tracks 50+ years of child survival across India and forecasts the next 25 years — for every state, every district, urban or rural area, and any year from 1971 to 2050.**

> **What is Infant Mortality Rate (IMR)?**
> Out of every **1,000 babies born alive**, IMR counts how many sadly do not survive to their first birthday. A lower number means healthier mothers, safer births, and more babies surviving.

![80-Year Indian Infant Mortality Rate Trajectory (1971–2050)](outputs/figures/04_india_80yr_trajectories_1971_2050.png)

---

## 💡 Why Did We Build This?

1. **Missing official numbers:** India's latest national health survey (**NFHS-6, 2023–24**) published rich health data — hospital births, prenatal checkups, child nutrition, vaccines, and women's education — but **left out infant mortality numbers**.
2. **No single place to see the whole picture:** India's official annual government registry (**SRS**) tracks states going back to 1971, but does not give district-level numbers, future forecasts, or "what-if" policy simulations.
3. **One unified answer, zero confusion:** Earlier models split short-term trends and health surveys into separate tools that gave contradictory numbers. This platform merges **54 years of Indian government records (1971–2024)**, **four rounds of NFHS health surveys (2005–2024)**, and **UN global child-health progress data** into **ONE single model** so every map, state table, district estimate, and policy simulation agrees seamlessly.

---

## ✨ What Can Anyone Do With This Tool?

- **🗺️ Check any state & any year (1971–2050):** Pick any of India's **36 States & Union Territories** (or All-India), choose **Total, Rural, or Urban**, and see how IMR changed from **1971** and **NFHS-4 (2015)** through **2024** — and where it is headed up to **2050**.
- **📍 Zoom into all 714 Indian districts:** Spot high-risk districts, see which local health factors drive risk, and compare how districts improve from 2024 to 2050.
- **🎛️ Test "What-If" Health Policies:** Move simple sliders (e.g., *"What if Uttar Pradesh raises prenatal checkups to 90% and cuts child stunting?"*) and instantly see the projected drop in IMR and **estimated baby lives saved per 100,000 births**.
- **📄 Upload your own spreadsheet (CSV):** Drop in any health indicators table for a new region and get instant IMR estimates with safety ranges.

---

## 📈 Where Is India Headed? (1971 → 2050 at a Glance)

In **1971**, India lost **129 babies** per 1,000 live births. Over the past 50+ years — thanks to vaccines, hospital deliveries, and better maternal care — that number dropped by more than **80%**, reaching **24** in 2024. Our model projects India will drop below **9** by **2050** (likely range: **5.8 to 14.2**).

| Region | 1971 *(Official)* | 2000 *(Official)* | 2015 *(NFHS-4 Start)* | 2024 *(Official / Model)* | 2030 *(Forecast)* | 2037 *(Forecast)* | 2050 *(Forecast & Likely Range)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All-India** | 129 | 68 | 37.8 | 24.0 / **23.9** | 19.0 | 14.3 | **8.9** *(5.8 – 14.2)* |
| **Madhya Pradesh** | 145 | 87 | 51.3 | 36.0 / **36.0** | 27.8 | 20.8 | **12.5** *(7.9 – 20.4)* |
| **Uttar Pradesh** | 162 | 83 | 47.9 | 35.0 / **34.4** | 27.2 | 20.2 | **12.1** *(7.7 – 19.8)* |
| **Bihar** | — | 62 | 41.3 | 23.0 / **25.1** | 20.2 | 15.4 | **9.5** *(6.2 – 15.3)* |
| **Kerala** | 58 | 14 | 11.1 | 8.0 / **6.3** | 6.6 | **5.4** *(4.2 – 7.3)* | **3.9** *(2.9 – 5.6)* |

*(Notice: Even on **2024**, the model was never allowed to peek at 2024's real answer — it predicted **23.9** for India vs real **24.0**, **34.4** for Uttar Pradesh vs real **35.0**, and **36.0** for Madhya Pradesh vs real **36.0**!)*

---

## 🎯 How Accurate Is It? (Tested Fairly Without Peeking)

Because **2050 hasn't happened yet**, how do we know whether a 25-year forecast can be trusted?

We ran **time-machine tests**: we hid recent years from the model — pretending today was **2023, 2022, 2019, 2015, 2004, or 1999** — and forced it to predict **2024** strictly from older data. Then we scored its guesses against the real 2024 government numbers.

![Verified Accuracy Across 1-Year to 25-Year Horizons](outputs/figures/01_unified_model_accuracy_overview.png)

| How Far Ahead We Tested | What This Proves | Accuracy Across Major States | Average Miss *(per 1,000 births)* | Accuracy Weighted by Population |
|---|---|---:|---:|---:|
| **1 Year Ahead** *(2023 → 2024)* | Accuracy of **2025** forecast | **96.3%** | **0.8 deaths** | **97.1%** |
| **2 Years Ahead** *(2022 → 2024)* | Accuracy of **2026** forecast | **92.9%** | **1.5 deaths** | **94.3%** |
| **5 Years Ahead** *(2019 → 2024)* | Accuracy of **2029** forecast | **90.2%** | **2.0 deaths** | **92.4%** |
| **9–10 Years Ahead** *(2015/14 → 2024)* | Accuracy from **NFHS-4** onward | **83.5% – 84.0%** | **3.3 deaths** | **86.6%** |
| **15 Years Ahead** *(2009 → 2024)* | Accuracy of **2039** forecast | **81.0%** | **4.0 deaths** | **86.3%** |
| **20 Years Ahead** *(2004 → 2024)* | Accuracy of **2044** forecast | **84.3%** | **3.3 deaths** | **86.3%** |
| **25 Years Ahead** *(1999 → 2024)* | Accuracy of **2049–2050** forecast | **84.6%** | **3.1 deaths** | **85.2%** |
| **All-India 25-Year Test** *(1975–2024)* | 25 separate 25-year national tests | **86.4%** | **6.0 deaths** | — |
| **Brand-New / Unseen Region** *(0 history)* | Accuracy on uploaded custom CSVs | **86.8%** | **2.7 deaths** | — |

> **Plain-English Takeaway:** Across **every single time horizon — from 1 year ahead to 25 years ahead — the model beats 80% accuracy** (well above the 75% benchmark), and vastly outperforms simply assuming past numbers stay unchanged.

---

## 🧩 How the System Works (In Plain English)

### 1. The Big Picture: From Raw Government Data to Live Predictions

```mermaid
flowchart TB
    subgraph Inputs["1. Official Public Health Data"]
        A1["Indian Health Surveys (NFHS 3, 4, 5 & 6)<br/>Hospital births, checkups, nutrition, vaccines, schooling"]
        A2["54 Years of Official India Birth & Death Records<br/>Annual SRS IMR from 1971 to 2024"]
        A3["714 Indian District Factsheets<br/>Local health & nutrition profiles"]
        A4["UN Global Child Survival History (1950–2024)<br/>How peer Asian countries reduced IMR over decades"]
    end

    subgraph Brain["2. ONE Unified Prediction Model (unified_imr_model.joblib)"]
        B1["Short-Term Engine (2015–2026)<br/>Blends recent trends + latest NFHS-6 health gains<br/>(96.3% 1-yr accuracy)"]
        B2["Long-Term Engine (2027–2050 & 1971–2014)<br/>Learns realistic multi-decade slowdown curves<br/>so IMR smoothly approaches modern medical limits<br/>(84.6% 25-yr accuracy)"]
        B3["Health-Factor Engine (Districts, Policy & CSVs)<br/>Maps maternal care, nutrition & schooling to IMR<br/>and aligns every district to its parent state"]
    end

    subgraph Apps["3. What You See & Use"]
        C1["Interactive Web Dashboard<br/>Maps, 80-yr charts, 714 districts & Policy Simulator"]
        C2["One-Line Command Tool<br/>Ask for any state, district, year, or CSV"]
        C3["Ready-to-Use Spreadsheets & Charts<br/>Full 1971–2050 tables & 7 visual reports"]
    end

    A1 & A2 --> B1
    A2 & A4 & A1 --> B2
    A1 & A3 --> B3
    B1 & B2 & B3 --> C1 & C2 & C3
```

### 2. What Happens When You Ask a Question?

```mermaid
flowchart LR
    Q["Your Question<br/>(State, District, Year, Policy, or CSV)"] --> Type{"What did you ask for?"}

    Type -- "A State in 1971–2014" --> Past["Tracks 54-year historical progress<br/>against official government records"]
    Type -- "A State in 2015–2026" --> Near["Uses high-precision short-term model<br/>(NFHS-4/5/6 + recent state records)"]
    Type -- "A State in 2027–2050" --> Future["Projects smoothly from 2026 using<br/>long-term demographic progress + NFHS-6 momentum"]
    Type -- "One of 714 Districts" --> Dist["Starts from parent state's IMR & adjusts<br/>up or down using that district's local health score"]
    Type -- "Policy What-If Sliders" --> Policy["Starts from state's exact IMR, recalculates health<br/>scores & shows babies' lives saved per 100,000 births"]
    Type -- "Your Own CSV File" --> CSV["Scores each row using maternal, child & schooling<br/>indicators — no historical IMR needed"]

    Past & Near & Future & Dist & Policy & CSV --> Ans["One Consistent Answer +<br/>90% Likely Range + Risk Level"]
```

### 3. How We Test Honestly (Zero Cheating)

```mermaid
flowchart LR
    T1["Step 1: Pick a past cutoff year<br/>(e.g., 1999, 2004, 2015, or 2023)"] --> T2["Step 2: Hide ALL future data<br/>Model only sees records up to that cutoff"]
    T2 --> T3["Step 3: Predict untouched 2024<br/>(1 year to 25 years into the future)"]
    T3 --> T4["Step 4: Compare against real 2024<br/>Verify >75% accuracy & calibrate 90% safety ranges"]
```

### 4. Interactive Policy Simulator Flow

```mermaid
sequenceDiagram
    actor You as User / Policymaker
    participant App as Streamlit Dashboard
    participant AI as Unified IMR Model

    You->>App: Pick a state & year (e.g., Uttar Pradesh, 2024 or 2035)
    App->>AI: Fetch baseline IMR & real NFHS-6 health numbers
    AI-->>App: Shows IMR, 1971–2050 trend chart & 90% likely range
    You->>App: Move sliders (more checkups, less stunting, higher schooling)
    App->>AI: Recalculate IMR & measure each slider's exact contribution
    AI-->>App: Shows new IMR, estimated infant lives saved & breakdown chart
```

---

## 🚀 Try It Yourself in 3 Easy Steps

### Step 1: Install the required Python libraries
```bash
pip install -r requirements.txt
```

### Step 2: Open the Interactive Dashboard (Recommended)
```bash
streamlit run app/streamlit_app.py
```
This opens a 4-tab web app in your browser:
1. **India Explorer (1971–2050):** Pick any state and drag the year slider from 1971 to 2050 to see live predictions, official history, and interactive India maps.
2. **714-District Explorer:** Filter districts by state, risk level, or name across 2024–2050.
3. **Policy "What-If" Simulator:** Move 12 health, nutrition, and education sliders and watch infant mortality drop in real time.
4. **Accuracy & Drivers:** Inspect all 1-to-25-year time-machine tests and see which health factors matter most.

### Step 3: Or Ask Quick Questions Directly in Your Terminal
```bash
# Predict Kerala's IMR in 2037 or 2050
PYTHONPATH=src python3 scripts/predict_dataset.py --state "Kerala" --year 2037
PYTHONPATH=src python3 scripts/predict_dataset.py --state "Kerala" --year 2050

# See Uttar Pradesh's full trajectory from NFHS-4 (2015) to 2050
PYTHONPATH=src python3 scripts/predict_dataset.py --state "Uttar Pradesh" --years 2015-2050

# See All-India's 80-year trajectory (1971 to 2050)
PYTHONPATH=src python3 scripts/predict_dataset.py --state "India" --years 1971-2050

# Check a specific district (e.g., Lucknow in 2050)
PYTHONPATH=src python3 scripts/predict_dataset.py --state "Uttar Pradesh" --district "Lucknow" --year 2050

# Predict IMR on your own CSV health spreadsheet
PYTHONPATH=src python3 scripts/predict_dataset.py --input your_health_data.csv --output predictions.csv
```

---

## 🖼️ Ready-Made Visual Reports (`outputs/figures/`)

1. **`01_unified_model_accuracy_overview.png`** — How accuracy holds above 80% from 1 year out to 25 years out.
2. **`02_unseen_2024_backtest_all34.png`** — Real vs. predicted 2024 IMR across all 34 SRS states.
3. **`03_long_horizon_25yr_validation.png`** — Proof that predicting 20–25 years ahead (`1999 → 2024` & `2004 → 2024`) stays closely aligned with reality.
4. **`04_india_80yr_trajectories_1971_2050.png`** — 80-year child-survival trends for India and 6 major states.
5. **`05_state_rankings_2024_to_2050.png`** — Every state's progress from 2015 (NFHS-4) → 2024 → 2050.
6. **`06_feature_importance_drivers.png`** — Top 15 health and social factors that increase or reduce infant mortality.
7. **`07_district_risk_distribution.png`** — How India's 714 districts shift toward lower risk between 2024 and 2050.

---

<details>
<summary><strong>🔬 For Data Scientists & Technical Reviewers (Click to expand full methodology, metrics & folder structure)</strong></summary>

### Model Components Inside `outputs/models/unified_imr_model.joblib`
- **Canonical Target Scale:** India's official annual RGI SRS IMR (deaths per 1,000 live births). Rural/Urban structural training rows scale official annual SRS Total IMR by within-round NFHS-4/5 area-to-total ratios (`[0.45, 1.75]`), eliminating survey-vs-registry scale divergence.
- **Near-Term Dynamic Refiners (`2015–2026`):**
  - `h=1` (`Ridge_K16`, selected via strictly causal `2021–2023` expanding-window CV): fuses 14 strictly pre-target spike-immune Theil-Sen/EMA/multi-lag SRS features + 16 NFHS-4/5/6 features. Untouched 2024 Major-22: **Unwt $R^2 = 98.43\%$**, **Pop-Wt $R^2 = 99.03\%$**, **WAPE = `96.25%`**, **MAE = `0.78`**, **100% within ±3 IMR**.
  - `h=2` (`Unified_H2_Ensemble`: `Huber_K16_Sqrt` + `Ridge_K16_Sqrt` + `BayesianRidge_K16_Sqrt`): Untouched 2024 Major-22 **Unwt $R^2 = 95.45\%$**, **WAPE = `92.93%`**, **Pop-Wt $R^2 = 96.78\%$** (All-34 Combined `h=1`+`h=2` 2024: **Unwt $R^2 = 93.08\%$**, **Pop-Wt $R^2 = 98.83\%$**).
- **Long-Horizon Demographic Engine (`2027–2050` & `1971–2014`):**
  - `UNIGMEDemographicForecaster`: Non-parametric kernel-smoothed UN IGME B3 excess-IMR Annual Rate of Reduction curve $r_{\text{global}}(y)$ learned strictly on pre-$t_0$ Asian & emerging transition peers (`1950–t0`) above biomedical neonatal floor $y_{\text{floor}} = 1.6$, combined with Empirical-Bayes AR(1) mean-reverting state deviations ($\rho = 0.88$) and a bounded NFHS-6 structural velocity adjustment ($\pm 0.4\%$/yr).
  - Seamlessly stitched to each state's unified 2026 prediction, with log-excess conformal 90% prediction intervals calibrated directly from 54-year multi-origin rolling residuals.
  - Strictly out-of-time 25-year state backtest (`Train <= 1999 → Untouched 2024`): **WAPE = `84.60%`**, **$R^2 = 80.05\%$**, **Pop-Wt $R^2 = 78.52\%$**, **MAE = `3.13`**. All-India 54-year rolling national backtest (`1975–2024`, `h=25`, `n=25`): **WAPE = `86.36%`**, **$R^2 = 76.32\%$**.
- **Zero-Lag Structural Cores & Reconciliation:**
  - State core (`Unified_Structural_Ensemble`, 56 shift-free indicators + 10 domain indices + 2 area flags = 68 features): Unseen 2024 Major-22 **Pop-Wt $R^2 = 89.78\%$**, **WAPE = `86.81\%$**, **Unwt $R^2 = 83.22\%$** (zero lags, zero state IDs). Powers Ladakh, Rural/Urban reconciliation, custom CSVs, and Monte-Carlo Shapley policy simulation.
  - District core (`ElasticNet_Sqrt`, 42 matched district indicators + 10 indices + 2 strata = 54 features): Unseen 2024 All-34 **$R^2 = 78.18\%$**, **Spearman $\rho = 88.81\%$**. All 714 districts reconcile multiplicatively to their parent state's unified IMR (max parent-state mean gap = **`0.0033` IMR pts**).
  - National aggregate (`2015–2050`): live-birth-weighted (`pop × TFR`) bottom-up aggregation across all 36 States/UTs.

### Rebuilding & Testing Locally
```bash
# Re-run full pipeline (data -> training -> 1-to-25yr validation -> 1971-2050 CSVs -> 7 PNG charts)
PYTHONPATH=src python3 scripts/run_pipeline.py

# Run all 14 automated unit, leakage, reconciliation, accuracy & CLI tests
PYTHONPATH=src pytest -v tests
```

### Repository Layout
```text
├── app/streamlit_app.py                      # 4-tab unified Streamlit + Plotly dashboard
├── data/
│   ├── raw/                                  # NFHS-3..6 state CSV, 714-district CSV, India GeoJSON
│   ├── reference/                            # 54-yr RGI SRS/RBI panel (1971-2024) & UN IGME global peers
│   └── processed/                            # Cleaned state, district & unified causal panels
├── outputs/
│   ├── models/unified_imr_model.joblib       # ONE single unified production model (1971-2050)
│   ├── predictions/                          # 1971-2050 & 2015-2050 state CSVs + 714 reconciled districts
│   ├── metrics/                              # evaluation_report.json + 1-to-25yr backtest CSVs
│   └── figures/                              # 7 publication-grade PNG charts
├── scripts/
│   ├── run_pipeline.py                       # End-to-end training, validation & export orchestrator
│   └── predict_dataset.py                    # Universal single-query & external CSV CLI
├── src/imr_predictor/                        # config, data_pipeline, modeling, unified_model, inference, reporting
└── tests/                                    # 14 automated verification tests
```

### Data Provenance & Governance
- **NFHS-3 to NFHS-6 State Panel:** IIPS / MoHFW fact sheets (`drpakhare/NFHS-6`, AIIMS Bhopal).
- **NFHS-5 & NFHS-6 District Factsheets:** 714 districts across 35 surveyed States/UTs (`nabinpatra007/nfhs6-district-data-india`), with IIPS small-sample reliability flags (`High` / `Medium` / `Low`).
- **54-Year Official SRS History (`1971–2024`):** Office of the Registrar General of India (RGI) SRS Bulletins & RBI *Handbook of Statistics on Indian States*.
- **UN IGME Global Mortality Peers (`1950–2024`):** UN Inter-agency Group for Child Mortality Estimation via Our World in Data.
- **Note:** District IMR values are ecologically reconciled estimates (official district fact sheets do not publish direct IMR).

</details>
