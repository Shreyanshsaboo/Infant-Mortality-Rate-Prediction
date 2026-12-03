# 🩺 India Infant Mortality Rate (IMR) Predictor (1971–2050)

**One unified, easy-to-use AI platform that tracks 54 years of child survival across India and forecasts the next 26 years — for every state, every district, urban or rural area, three future policy scenarios, and any year from 1971 to 2050.**

> **What is Infant Mortality Rate (IMR)?**
> Out of every **1,000 babies born alive**, IMR counts how many sadly do not survive to their first birthday. A lower number means healthier mothers, safer births, and more babies surviving.

![80-Year Indian Infant Mortality Rate Trajectory (1971–2050)](outputs/figures/04_india_80yr_trajectories_1971_2050.png)

---

## 💡 Why Did We Build This?

1. **Missing official numbers:** India's latest national health survey (**NFHS-6, 2023–24**) published rich health data — hospital births, prenatal checkups, child nutrition, vaccines, and women's education — but **left out infant mortality numbers**.
2. **No single place to see the whole picture:** India's official annual government registry (**SRS**) tracks states back to 1971, but does not offer district-level numbers, 2050 forecasts, UN SDG target countdowns, or interactive "what-if" policy testing.
3. **One unified answer, zero confusion:** Earlier tools split short-term trends and health surveys into separate models that contradicted one another. This platform fuses **54 years of Indian government records (1971–2024)**, **four rounds of NFHS health surveys (2005–2024)**, and **UN global child-survival progress data** into **ONE single model** so every map, state table, district estimate, scenario forecast, and policy simulation agrees seamlessly.

---

## ✨ What Can Anyone Do With This Tool?

- **🗺️ Check any state & any year (1971–2050):** Pick any of India's **36 States & Union Territories** (or All-India), choose **Total, Rural, or Urban**, compare multiple states side-by-side, and track progress from **1971** and **NFHS-4 (2015)** all the way to **2050**.
- **🎯 Explore 3 Future Scenarios & UN SDG Countdown:** Compare **Baseline**, **Accelerated SDG 3.2 (Universal Care)**, and **Conservative** paths through 2050 — and see the exact year each state crosses the UN child-survival benchmark (**IMR ≤ 12**).
- **📍 Zoom into all 714 Indian districts:** Spot high-risk districts, see which local health factors drive risk, and track district improvement from 2024 to 2050.
- **🎛️ Test Guaranteed-Realistic "What-If" Health Policies:** Click one of **4 ready-made health packages** (*NHM Maternal Care Boost*, *Poshan Abhiyaan Nutrition*, *Girls' Education & Delayed Marriage*, or *Kerala Convergence*) or move 12 individual sliders to see **instant IMR drops**, exact factor breakdowns, and **cumulative baby lives saved through 2050**.
- **📤 Upload your own spreadsheet (CSV) right in the browser:** Drop in any health indicators CSV for a new region and get instant IMR predictions, safety ranges, and downloadable results.

---

## 📈 Where Is India Headed? (1971 → 2050 & UN SDG 3.2 Countdown)

In **1971**, India lost **129 babies** per 1,000 live births. Over the past 50+ years — thanks to vaccines, hospital deliveries, and better maternal care — that number fell by more than **80%**, reaching **24** in 2024. Our model projects India will drop to **9.1** by **2050** under current trends — or **6.9** with accelerated maternal & child care, hitting the UN SDG 3.2 target (**IMR ≤ 12**) **4 years earlier (2038 instead of 2042)**!

![3-Scenario Fan Chart and UN SDG 3.2 Countdown](outputs/figures/08_policy_scenarios_and_sdg_2050.png)

| Region | 1971 *(Official)* | 2000 *(Official)* | 2015 *(NFHS-4)* | 2024 *(Official / Model)* | 2030 *(Forecast)* | 2050 *(Baseline & 90% Range)* | Year Reaching UN SDG ≤ 12 *(Baseline / Accelerated)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All-India** | 129 | 68 | 37.8 | 24.0 / **23.9** | 19.1 | **9.1** *(6.1 – 14.1)* | **2042** / **2038** *(-4 yrs)* |
| **Madhya Pradesh** | 145 | 87 | 51.4 | 36.0 / **35.8** | 27.8 | **12.3** *(8.0 – 19.6)* | >2050 / **2045** *(-6 yrs)* |
| **Uttar Pradesh** | 162 | 83 | 48.0 | 35.0 / **34.4** | 27.8 | **12.5** *(8.1 – 19.9)* | >2050 / **2045** *(-6 yrs)* |
| **Bihar** | — | 62 | 41.5 | 23.0 / **25.1** | 20.7 | **9.9** *(6.6 – 15.5)* | **2045** / **2040** *(-5 yrs)* |
| **Kerala** | 58 | 14 | 11.0 | 8.0 / **6.4** | 6.6 | **4.0** *(3.1 – 5.6)* | **Achieved (≤2024)** |

*(Even on **2024**, the model was never allowed to peek at 2024's real numbers — it predicted **23.9** for India vs real **24.0**, **35.8** for Madhya Pradesh vs real **36.0**, and **34.4** for Uttar Pradesh vs real **35.0**!)*

---

## 🎯 How Accurate Is It? (Tested Fairly Without Peeking)

Because **2050 hasn't happened yet**, how do we know a 25-year forecast can be trusted?

We ran **time-machine tests**: we hid recent years from the model — pretending today was **2023, 2022, 2019, 2015, 2004, or 1999** — and forced it to predict **2024** strictly from older data. Then we scored its guesses against the real 2024 government numbers.

![Verified Accuracy Across 1-Year to 25-Year Horizons](outputs/figures/01_unified_model_accuracy_overview.png)

| How Far Ahead We Tested | What This Proves | Accuracy Across Major States | Average Miss *(per 1,000 births)* | Accuracy Weighted by Population |
|---|---|---:|---:|---:|
| **1 Year Ahead** *(2023 → 2024)* | Accuracy of **2025** forecast | **96.4%** *(98.6% R²)* | **0.75 deaths** | **97.1%** *(99.1% R²)* |
| **2 Years Ahead** *(2022 → 2024)* | Accuracy of **2026** forecast | **92.9%** *(95.5% R²)* | **1.47 deaths** | **94.3%** *(96.8% R²)* |
| **5 Years Ahead** *(2019 → 2024)* | Accuracy of **2029** forecast | **90.4%** *(92.3% R²)* | **2.00 deaths** | **92.8%** *(95.4% R²)* |
| **9–10 Years Ahead** *(2015/14 → 2024)* | Accuracy from **NFHS-4** onward | **84.4% – 85.1%** | **3.16 deaths** | **87.3% – 87.9%** |
| **15 Years Ahead** *(2009 → 2024)* | Accuracy of **2039** forecast | **82.5%** | **3.65 deaths** | **88.5%** |
| **20 Years Ahead** *(2004 → 2024)* | Accuracy of **2044** forecast | **84.6%** | **3.22 deaths** | **87.2%** |
| **25 Years Ahead** *(1999 → 2024)* | Accuracy of **2049–2050** forecast | **85.3%** *(81.2% R²)* | **3.00 deaths** | **86.9%** *(83.3% R²)* |
| **All-India 25-Year Test** *(1975–2024)* | 25 separate 25-year national tests | **86.7%** | **5.83 deaths** | — |
| **Brand-New / Unseen Region** *(0 history)* | Accuracy on uploaded custom CSVs | **86.8%** | **2.73 deaths** | — |

> **Plain-English Takeaway:** Across **every single horizon from 1 year to 25 years ahead**, the model beats **82% accuracy** (well above the 75% benchmark), and its 90% safety ranges capture the true outcome **90.3%–90.8%** of the time across 54 years of historical tests!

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

    subgraph Brain["2. ONE Unified Prediction Model (unified_imr_model.joblib v3.0)"]
        B1["Short-Term Engine (2015–2026)<br/>3-model robust blend of recent trends + NFHS-6 gains<br/>(96.4% 1-yr accuracy / 98.6% R²)"]
        B2["Long-Term Engine (2027–2050 & 1971–2014)<br/>Blends UN peer + Indian slowdown curves, low-IMR floor<br/>& causal NFHS health readiness (85.3% 25-yr accuracy)"]
        B3["100% Monotone Policy & District Engine<br/>Guarantees realistic medical slider directions (12/12)<br/>& aligns all 714 districts to their parent state"]
    end

    subgraph Apps["3. What You See & Use"]
        C1["5-Tab Interactive Web Dashboard<br/>Maps, 3 scenarios, 714 districts, Policy Presets & CSV Upload"]
        C2["One-Line Command Tool<br/>Query states, districts, scenarios, SDG years, presets or CSVs"]
        C3["Ready-to-Use Spreadsheets & Charts<br/>1971–2050 tables, SDG milestones & 8 visual reports"]
    end

    A1 & A2 --> B1
    A2 & A4 & A1 --> B2
    A1 & A3 --> B3
    B1 & B2 & B3 --> C1 & C2 & C3
```

### 2. What Happens When You Ask a Question?

```mermaid
flowchart LR
    Q["Your Question<br/>(State, District, Year, Scenario, Policy, or CSV)"] --> Type{"What did you ask for?"}

    Type -- "A State in 1971–2014" --> Past["Tracks 54-year historical progress<br/>against official government records"]
    Type -- "A State in 2015–2026" --> Near["Uses high-precision short-term blend<br/>(NFHS-4/5/6 + recent state records)"]
    Type -- "A State in 2027–2050" --> Future["Projects Baseline, Accelerated SDG & Conservative<br/>paths using UN+India curve + NFHS readiness"]
    Type -- "One of 714 Districts" --> Dist["Starts from parent state's IMR & adjusts<br/>up or down using that district's local health score"]
    Type -- "Policy Sliders / Presets" --> Policy["Applies 100% medically monotone engine & projects<br/>cumulative baby lives saved through 2050"]
    Type -- "Your Own CSV File" --> CSV["Scores each row using maternal, child & schooling<br/>indicators — no historical IMR needed"]

    Past & Near & Future & Dist & Policy & CSV --> Ans["One Consistent Answer +<br/>90% Likely Range + Risk Level"]
```

### 3. How We Test Honestly (Zero Cheating)

```mermaid
flowchart LR
    T1["Step 1: Pick a past cutoff year<br/>(e.g., 1999, 2004, 2015, or 2023)"] --> T2["Step 2: Hide ALL future data<br/>Model only sees records & surveys released <= cutoff"]
    T2 --> T3["Step 3: Predict untouched 2024<br/>(1 year to 25 years into the future)"]
    T3 --> T4["Step 4: Compare against real 2024<br/>Verify >82% accuracy & ~90% interval calibration"]
```

### 4. Interactive Policy Simulator & Lives Saved Flow

```mermaid
sequenceDiagram
    actor You as User / Policymaker
    participant App as 5-Tab Streamlit Dashboard
    participant AI as Unified IMR Model (v3.0)

    You->>App: Pick a state & click a Policy Preset (e.g., Uttar Pradesh + Kerala Package)
    App->>AI: Fetch baseline IMR & real NFHS-6 health indicators
    AI-->>App: Returns exact canonical IMR + 2024–2050 baseline path
    You->>App: Adjust any of the 12 maternal, nutrition, vaccine, or schooling sliders
    App->>AI: Run 100% Monotone Policy Engine & 2024–2050 projection
    AI-->>App: Shows guaranteed-realistic IMR drop, exact breakdown & cumulative lives saved!
```

---

## 🚀 Try It Yourself in 3 Easy Steps

### Step 1: Install the required Python libraries
```bash
pip install -r requirements.txt
```

### Step 2: Open the Interactive 5-Tab Dashboard (Recommended)
```bash
streamlit run app/streamlit_app.py
```
This opens a **5-tab web app** in your browser:
1. **🗺️ India Explorer & 1971–2050 Scenarios:** Pick any state, drag the year slider from 1971 to 2050, toggle **3-Scenario Fan lines**, compare multiple states side-by-side, inspect the interactive India map, and check the **UN SDG 3.2 Target Year Table**.
2. **📍 714-District Risk Explorer:** Filter districts by state, risk level, or name across 2024–2050.
3. **🎛️ 100% Monotone Policy Simulator:** Try **4 one-click health policy packages** or move 12 individual sliders to see guaranteed-realistic IMR drops, exact breakdown charts, and **cumulative infant lives saved through 2050**.
4. **🔬 Validation (1–25 Yr) & Diagnostics:** Inspect all 1-to-25-year time-machine tests, the **empirical 90% safety-range calibration audit**, and the top health risk/protective drivers.
5. **📤 Upload Custom CSV & Predict:** Drag-and-drop your own health CSV (or download our 3-region sample template) to get instant canonical IMR predictions and downloadable CSV results.

### Step 3: Or Ask Quick Questions Directly in Your Terminal
```bash
# Predict Kerala's IMR in 2037 or 2050
PYTHONPATH=src python3 scripts/predict_dataset.py --state "Kerala" --year 2037
PYTHONPATH=src python3 scripts/predict_dataset.py --state "Kerala" --year 2050

# Compare 3 future scenarios (Baseline, Accelerated SDG 3.2, Conservative) for India (2024-2050)
PYTHONPATH=src python3 scripts/predict_dataset.py --state "India" --scenarios

# View the UN SDG 3.2 Target Year Countdown across India & all 36 States/UTs
PYTHONPATH=src python3 scripts/predict_dataset.py --sdg-milestones

# Simulate a curated policy package & cumulative lives saved through 2050
PYTHONPATH=src python3 scripts/predict_dataset.py --state "Uttar Pradesh" --preset "Kerala Convergence Package"

# Check a specific district (e.g., Lucknow in 2050)
PYTHONPATH=src python3 scripts/predict_dataset.py --state "Uttar Pradesh" --district "Lucknow" --year 2050

# Predict IMR on your own CSV health spreadsheet
PYTHONPATH=src python3 scripts/predict_dataset.py --input your_health_data.csv --output predictions.csv
```

---

## 🖼️ Ready-Made Visual Reports (`outputs/figures/`)

1. **`01_unified_model_accuracy_overview.png`** — How accuracy holds above **82%** from 1 year out to 25 years out.
2. **`02_unseen_2024_backtest_all34.png`** — Real vs. predicted 2024 IMR across all 34 SRS states.
3. **`03_long_horizon_25yr_validation.png`** — Proof that predicting 20–25 years ahead (`1999 → 2024` & `2004 → 2024`) stays closely aligned with reality.
4. **`04_india_80yr_trajectories_1971_2050.png`** — 80-year child-survival trends for India and 6 major states.
5. **`05_state_rankings_2024_to_2050.png`** — Every state's progress from 2015 (NFHS-4) → 2024 → 2050.
6. **`06_feature_importance_drivers.png`** — Top 15 health and social factors that increase or reduce infant mortality.
7. **`07_district_risk_distribution.png`** — How India's 714 districts shift toward lower risk between 2024 and 2050.
8. **`08_policy_scenarios_and_sdg_2050.png`** — 3-Scenario Fan Chart (`2024–2050`) & UN SDG 3.2 Countdown showing years saved by universal care.

---

<details>
<summary><strong>🔬 For Data Scientists & Technical Reviewers (Click to expand full v3.0 methodology, metrics & folder structure)</strong></summary>

### Model Components Inside `outputs/models/unified_imr_model.joblib` (`v3.0.0`)
- **Canonical Target Scale:** India's official annual RGI SRS IMR (deaths per 1,000 live births). Rural/Urban structural training rows scale official annual SRS Total IMR by within-round NFHS-4/5 area-to-total ratios (`[0.45, 1.75]`), eliminating survey-vs-registry scale divergence.
- **Near-Term Dynamic Refiners (`2015–2026`):**
  - `h=1` (`Unified_H1_Ensemble`: 45% `Ridge_K16` + 35% `Huber_K16` + 20% `BayesianRidge_K16`, selected via strictly causal `2021–2023` expanding-window CV): fuses 14 strictly pre-target spike-immune Theil-Sen/EMA/multi-lag SRS features + 16 NFHS-4/5/6 features. Untouched 2024 Major-22: **Unwt $R^2 = 98.57\%$**, **Pop-Wt $R^2 = 99.10\%$**, **WAPE = `96.40%`**, **MAE = `0.75`**, **100% within ±3 IMR**.
  - `h=2` (`Unified_H2_Ensemble`: `Huber_K16_Sqrt` + `Ridge_K16_Sqrt` + `BayesianRidge_K16_Sqrt`): Untouched 2024 Major-22 **Unwt $R^2 = 95.45\%$**, **WAPE = `92.93%`**, **Pop-Wt $R^2 = 96.78\%$** (All-34 Combined `h=1`+`h=2` 2024: **Unwt $R^2 = 93.15\%$**, **Pop-Wt $R^2 = 98.89\%$**, **WAPE = `91.00%`**).
- **Long-Horizon Demographic Engine (`2027–2050` & `1971–2014`):**
  - `UNIGMEDemographicForecaster v3`: Non-parametric kernel-smoothed excess-IMR Annual Rate of Reduction curve blending 88% pre-$t_0$ UN IGME global peer transitions (`1950–t0`) + 12% strictly pre-$t_0$ Indian major-state 5-year transitions above biomedical neonatal floor $y_{\text{floor}} = 1.8$ with low-IMR frontier tapering (`< 11`), population-adaptive Theil-Sen denoising (3-yr window for states ≥ 6M pop, 5-yr for smaller UTs), Empirical-Bayes AR(1) state deviations ($\rho = 0.88$), and strictly dated causal NFHS-3/4/5/6 excess health-readiness residuals (`NFHS-3 <= 2006`, `NFHS-4 <= 2016`, `NFHS-5 <= 2020`, `NFHS-6 <= 2024`).
  - Strictly out-of-time untouched 2024 backtests:
    - `h=9 yr (NFHS-4 2015→2024)`: **WAPE = `84.39%`**, **$R^2 = 76.50\%$**, **Pop-Wt $R^2 = 83.53\%$**, **MAE = `3.23`**.
    - `h=20 yr (2004→2024)`: **WAPE = `84.58%`**, **$R^2 = 74.05\%$**, **Pop-Wt $R^2 = 82.01\%$**, **MAE = `3.22`**.
    - `h=25 yr (1999→2024, validates 2049–2050)`: **WAPE = `85.27%`**, **$R^2 = 81.24\%$**, **Pop-Wt $R^2 = 83.33\%$**, **MAE = `3.00`**.
    - All-India 54-yr national rolling (`1975–2024`, `h=25`): **WAPE = `86.71%`**, **$R^2 = 76.39\%$**.
  - Conformal log-excess 90% PI calibration across 54-year rolling backtests (`h=5..25`): **empirical coverage = `90.3% – 90.8%`** (`outputs/metrics/unified_diagnostics_audit.csv`).
- **100% Monotone Policy Engine (`MonotonePolicyEngine`):**
  - Sign-constrained Ridge (`scipy.optimize.lsq_linear`, $\lambda = 140$) in $\sqrt{\text{IMR}}$ space on Major-22 canonical SRS IMR (`2015–2024`, secular year trend absorbed). Guarantees **12/12 strictly monotone clinical lever responses**, exact analytical additive decomposition ($s_1^2 - s_0^2 = (s_1 + s_0)\sum \Delta s_j$), 4 curated public-health presets, and 2024–2050 cumulative infant lives saved projections.
- **Zero-Lag Structural Cores & Hierarchical Reconciliation:**
  - State core (`Unified_Structural_Ensemble`, 68 features): Unseen 2024 Major-22 **Pop-Wt $R^2 = 89.78\%$**, **WAPE = `86.81\%$**, **Unwt $R^2 = 83.22\%$** (zero lags, zero state IDs).
  - District core (`ElasticNet_Sqrt`, 54 features): Unseen 2024 All-34 **$R^2 = 78.18\%$**, **Spearman $\rho = 88.81\%$**. All 714 districts reconcile multiplicatively to their parent state's unified IMR (max parent-state mean gap = **`0.0025` IMR pts**).

### Rebuilding & Testing Locally
```bash
# Re-run full pipeline (data -> training -> 1-to-25yr validation -> scenarios & SDG -> 8 PNG charts)
PYTHONPATH=src python3 scripts/run_pipeline.py

# Run all 21 automated unit, leakage, monotonicity, scenario, reconciliation, CLI & Streamlit tests
PYTHONPATH=src pytest -v tests
```

### Repository Layout
```text
├── app/streamlit_app.py                      # 5-tab unified Streamlit + Plotly dashboard (with CSV upload)
├── data/
│   ├── raw/                                  # NFHS-3..6 state CSV, 714-district CSV, India GeoJSON
│   ├── reference/                            # 54-yr RGI SRS/RBI panel (1971-2024) & UN IGME global peers
│   └── processed/                            # Cleaned state, district & unified causal panels
├── outputs/
│   ├── models/unified_imr_model.joblib       # ONE single unified production model (v3.0, 1971-2050)
│   ├── predictions/                          # 1971-2050 trajectories, 3 scenarios, SDG milestones & 714 districts
│   ├── metrics/                              # evaluation_report.json, diagnostics audit & 1-to-25yr backtest CSVs
│   └── figures/                              # 8 publication-grade PNG charts
├── scripts/
│   ├── run_pipeline.py                       # End-to-end training, validation & export orchestrator
│   └── predict_dataset.py                    # Universal single-query, scenario, preset, SDG & CSV CLI
├── src/imr_predictor/                        # config, data_pipeline, modeling, unified_model, inference, reporting
└── tests/                                    # 21 automated verification tests (incl. 12/12 monotonicity & UI smoke)
```

### Data Provenance & Governance
- **NFHS-3 to NFHS-6 State Panel:** IIPS / MoHFW fact sheets (`drpakhare/NFHS-6`, AIIMS Bhopal).
- **NFHS-5 & NFHS-6 District Factsheets:** 714 districts across 35 surveyed States/UTs (`nabinpatra007/nfhs6-district-data-india`), with IIPS small-sample reliability flags (`High` / `Medium` / `Low`).
- **54-Year Official SRS History (`1971–2024`):** Office of the Registrar General of India (RGI) SRS Bulletins & RBI *Handbook of Statistics on Indian States*.
- **UN IGME Global Mortality Peers (`1950–2024`):** UN Inter-agency Group for Child Mortality Estimation via Our World in Data.
- **Note:** District IMR values are ecologically reconciled estimates (official district fact sheets do not publish direct IMR).

</details>
