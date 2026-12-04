# Warm Lambda AI — Predictive Serverless Concurrency Optimizer

An end-to-end academic research prototype that processes serverless workload telemetry, forecasts near-future invocation demand using causal time-series machine learning, and computes bounded, hysteresis-stabilized warm concurrency recommendations using **Little's Law**.

All forecasting, Little's Law concurrency sizing, hysteresis state transitions, CSV validation, and discrete-time scaling simulations run strictly in the **Python backend**, exposed via a **FastAPI REST API** and visualized through a responsive **React + Vite + Tailwind CSS + Plotly.js** dark-mode cloud-observability dashboard.

---

## 1. Project Overview & Motivation

Serverless platforms (such as AWS Lambda, Google Cloud Functions, and Azure Functions) dynamically allocate execution environments on demand. When incoming traffic exceeds the pool of already-initialized (**warm**) execution environments, new sandboxes must undergo runtime and code initialization—incurring **cold-start latency**.

Engineering teams face a fundamental provisioning dilemma:
1. **Fixed Provisioned Concurrency:** Maintaining a static warm pool eliminates cold starts up to the fixed limit, but wastes substantial idle reserved capacity during quiet and low-traffic periods while still suffering cold starts during large bursts.
2. **Purely Reactive Autoscaling:** Adjusting capacity only *after* observing incoming demand incurs provisioning lag during sudden ramps or traffic spikes, exposing burst arrivals to cold starts.
3. **Predictive Concurrency Optimization (Warm Lambda AI):** By forecasting short-horizon invocation demand from causal historical telemetry and translating predicted arrival rates into warm concurrency requirements via **Little's Law**—paired with fast scale-up and conservative scale-down hysteresis—we can pre-warm execution environments ahead of predictable ramps and waves without maintaining excessive idle capacity.

### Non-Goals & Academic Scope
- Does **not** replace a cloud provider's native autoscaler.
- Does **not** guarantee zero cold starts (especially under instantaneous, unpredicted flash spikes).
- Does **not** modify live cloud infrastructure automatically.
- Does **not** present discrete-time simulated cold-start proxies as hardware microVM measurements.
- Runs **100% locally** without paid cloud services or API keys.

---

## 2. System Architecture

```mermaid
flowchart TD
    subgraph Telemetry["1. Workload Telemetry Layer"]
        GEN["Synthetic Workload Generator<br/>(src/generate_workload.py)"]
        CSV["Telemetry Storage<br/>(data/workload.csv or Custom CSV Upload)"]
        VAL["Strict Schema & Ordering Validator<br/>(load_and_validate_workload)"]
        GEN --> CSV --> VAL
    end

    subgraph Preproc["2. Causal Preprocessing & Feature Engineering (src/preprocess.py)"]
        AGG["Configurable Window Aggregation<br/>(Default: 1min Buckets)"]
        FEAT["Causal Feature Extractor (<= t)<br/>Lags, Rolling Mean/Std, Growth Rate,<br/>Duration, Cyclical Sin/Cos Time"]
        SPLIT["Chronological Split (No Shuffling)<br/>70% Train / 15% Val / 15% Test"]
        VAL --> AGG --> FEAT --> SPLIT
    end

    subgraph Forecasting["3. Demand Forecasting Layer (src/train_model.py, src/predict_demand.py)"]
        BASE["Baseline Forecasters<br/>(3-Step Rolling Mean & Last Value)"]
        RF["RandomForestRegressor<br/>(Multi-Horizon Joblib Bundle)"]
        SPLIT --> BASE
        SPLIT --> RF
    end

    subgraph Optimizer["4. Concurrency Recommendation Engine (src/recommend_concurrency.py)"]
        LITTLE["Little's Law Average Concurrency<br/>L_avg = lambda * d"]
        BURST["Burst & Clumpiness Buffer<br/>+ Safety Factor Margin"]
        HYST["Asymmetric Hysteresis & Bounds<br/>Fast Scale-Up / Cooldown Scale-Down<br/>Clamped to [C_min, C_max]"]
        BASE --> LITTLE
        RF --> LITTLE
        LITTLE --> BURST --> HYST
    end

    subgraph SimEval["5. Discrete-Time Simulator & Evaluation (src/simulator.py, src/evaluation.py)"]
        SIM["3-Policy Replay Simulator<br/>Fixed vs. Reactive vs. Predictive"]
        EVAL["Evaluation Pipeline<br/>MAE, RMSE, Cold-Start Proxy,<br/>Idle Capacity, Utilization"]
        HYST --> SIM --> EVAL
    end

    subgraph Interfaces["6. REST API & Observability Frontend"]
        API["FastAPI REST Backend<br/>(api/main.py — /docs)"]
        UI["React + Vite + Tailwind CSS + Plotly.js<br/>Observability Dashboard (frontend/)"]
        SIM --> API
        EVAL --> API
        API <-->|"REST JSON / Multipart CSV"| UI
    end
```

---

## 3. Repository Structure

```text
warm-lambda-ai/
├── data/
│   └── workload.csv                # Reproducible synthetic serverless telemetry (2,880 1-min windows)
├── src/
│   ├── __init__.py
│   ├── generate_workload.py        # Multi-regime workload generator & strict CSV validator
│   ├── preprocess.py               # Time-window aggregation, causal features, chronological split
│   ├── train_model.py              # Baseline & Random Forest training + Joblib persistence
│   ├── predict_demand.py           # Safe model loading, inference, and baseline fallback
│   ├── recommend_concurrency.py    # Little's Law sizing, burst buffer, bounds & hysteresis
│   ├── simulator.py                # Discrete-time replay comparing Fixed, Reactive & Predictive
│   └── evaluation.py               # End-to-end forecast and scaling strategy evaluation
├── api/
│   ├── __init__.py
│   └── main.py                     # FastAPI REST backend with CORS, Pydantic validation & /docs
├── frontend/
│   ├── index.html                  # Vite HTML entry point (dark mode default)
│   ├── package.json                # React 18, Vite, Tailwind CSS, Plotly.js dependencies
│   ├── vite.config.js              # Dev server & /api proxy to FastAPI (127.0.0.1:8000)
│   ├── tailwind.config.js          # Dark-mode Tailwind configuration
│   ├── postcss.config.js
│   └── src/
│       ├── main.jsx                # React root mount
│       ├── index.css               # Tailwind directives & observability styling
│       ├── api.js                  # Pure REST client communicating with FastAPI endpoints
│       ├── App.jsx                 # Observability dashboard (KPIs, controls, tabs, CSV upload)
│       └── components/
│           └── PlotlyChart.jsx     # Responsive Plotly.js component with dark/light theme support
├── models/
│   ├── rf_demand_model.joblib      # Trained Random Forest model bundle across horizons
│   ├── model_metadata.json         # Model metadata, feature importances & split metrics
│   └── evaluation_report.json      # Generated end-to-end evaluation summary
├── tests/
│   ├── test_preprocessing.py       # Tests for CSV validation, aggregation, alignment & leakage
│   ├── test_prediction.py          # Tests for Baseline, Random Forest, Joblib & fallback
│   ├── test_recommendation.py      # Tests for Little's Law, bounds, hysteresis & invalid inputs
│   └── test_simulator.py           # Tests for simulator fairness, causality & FastAPI endpoints
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 4. Telemetry Schema & Machine Learning Pipeline

### 4.1 Workload CSV Schema
| Column | Type | Required | Constraints & Description |
| :--- | :--- | :---: | :--- |
| `timestamp` | `string` (ISO-8601) | **Yes** | Strictly increasing chronological timestamps; no nulls or duplicates. |
| `invocations` | `float` / `int` | **Yes** | Finite, non-negative ($\ge 0$) invocation count in the time window. |
| `avg_duration_ms` | `float` | **Yes** | Finite, strictly positive ($> 0$) mean execution duration in milliseconds. |
| `p95_duration_ms` | `float` | Optional | 95th percentile execution duration in ms (defaults to $1.6 \times \text{avg\_duration\_ms}$). |
| `errors` | `int` | Optional | Error count in window ($\ge 0$, defaults to `0`). |
| `regime` | `string` | Optional | Traffic regime label (`quiet`, `regular`, `gradual_ramp`, `periodic`, `burst`). |

### 4.2 Causal Feature Engineering (`src/preprocess.py`)
To prevent look-ahead bias and target leakage, every feature at row $t$ is computed **exclusively from observations at or before time $t$**:
- **Current Window Observations:** `invocations`, `avg_duration_ms`, and instantaneous Little's Law concurrency `current_littles_concurrency`.
- **Lagged Invocation Counts:** `lag_1`, `lag_2`, `lag_3`, `lag_5`, `lag_10`, `lag_15`.
- **Causal Rolling Statistics:** `Rolling_Mean_3`, `Rolling_Mean_5`, `Rolling_Std_5`, `Rolling_Mean_15`, `Rolling_Std_15`, `Rolling_Max_10`, `Rolling_Min_10`.
- **Traffic Momentum & Growth Rates:** First differences (`diff_1`, `diff_3`), second-order difference (`acceleration`), and bounded relative growth rates (`growth_rate_1`, `growth_rate_5`).
- **Execution Duration Context:** `duration_lag_1`, `duration_rolling_mean_5`.
- **Cyclical Time-of-Day Encodings:** $\sin(2\pi \cdot m / 1440)$ and $\cos(2\pi \cdot m / 1440)$ where $m$ is minute of day.
- **Future Target Alignment:** For a forecast horizon $h \ge 1$ windows ahead, the supervised target at decision index $t$ is strictly:
  $$y_t = \text{invocations}_{t + h}$$

### 4.3 Chronological Splitting & Forecasting Models (`src/train_model.py`)
- **Chronological Split:** Datasets are partitioned sequentially into **70% Train**, **15% Validation**, and **15% Test** without shuffling.
- **Baseline Forecasters (`BaselineForecaster`):**
  1. `baseline_rolling_mean`: Predicts the mean of the 3 most recent windows ($\frac{1}{3}\sum_{k=0}^{2} N_{t-k}$).
  2. `baseline_last_value`: Naive persistence forecast ($\hat{N}_{t+h} = N_t$).
- **Machine Learning Forecaster (`RandomForestDemandForecaster`):**
  - Trains a Scikit-learn `RandomForestRegressor` (`n_estimators=120`, `max_depth=12`, `min_samples_leaf=3`, `random_state=42`) for horizons $h \in \{1, 3, 5, 10\}$.
  - Serializes the trained multi-horizon bundle to `models/rf_demand_model.joblib` via `joblib`.
  - Gracefully raises `InsufficientTrainingDataError` (or triggers an automatic baseline fallback during inference) if fewer than 25 valid feature rows are available.

---

## 5. Mathematical Formulation & Recommendation Engine

### 5.1 Little's Law for Average Concurrency
Given a forecast of $\hat{N}_{t+h}$ invocations arriving over a time window of length $W$ seconds (default $W = 60\text{ s}$) and an expected average execution duration $\bar{d}_{\text{ms}}$ (in milliseconds):

1. **Predicted Arrival Rate ($\lambda$, invocations/second):**
   $$\lambda = \frac{\hat{N}_{t+h}}{W}$$
2. **Expected Execution Duration ($\bar{d}$, seconds):**
   $$\bar{d} = \frac{\bar{d}_{\text{ms}}}{1000}$$
3. **Little's Law Time-Averaged Concurrency ($L_{\text{avg}}$):**
   $$L_{\text{avg}} = \lambda \times \bar{d} = \left(\frac{\hat{N}_{t+h}}{W}\right) \times \left(\frac{\bar{d}_{\text{ms}}}{1000}\right)$$

### 5.2 Average Concurrency vs. Burst/Peak Concurrency
Little's Law gives the **time-averaged** number of concurrent executions across window $W$. However, sub-minute arrivals are rarely uniform: Poisson arrival clumpiness or intra-window micro-bursts cause instantaneous peak concurrency to exceed $L_{\text{avg}}$.

`src/recommend_concurrency.py` explicitly separates average concurrency from estimated peak concurrency:
$$B_{\text{burst}} = m_{\text{burst}} \cdot \left( \frac{\sigma_{\text{inv}, 5}}{W}\bar{d} + 0.35\sqrt{L_{\text{avg}}} + L_{\text{avg}} \cdot \min(0.35 \cdot \max(g_1, 0), 0.50) \right)$$
$$C_{\text{peak\_est}} = S \cdot L_{\text{avg}} + B_{\text{burst}}, \qquad C_{\text{desired}} = \text{clip}\left(\lceil C_{\text{peak\_est}} \rceil, C_{\min}, C_{\max}\right)$$
where $S \ge 1.0$ is the configurable safety factor, $\sigma_{\text{inv}, 5}$ is the 5-window rolling invocation standard deviation, and $g_1$ is the recent relative traffic growth rate.

### 5.3 Asymmetric Scale-Up / Scale-Down Hysteresis
To prevent premature termination ("thrashing") of warm sandboxes during brief 1-minute traffic dips:
1. **Fast Scale-Up ($C_{\text{desired}} > C_{\text{current}}$):** Immediately provisions $C_{\text{rec}} = C_{\text{desired}}$ and resets `low_demand_streak = 0`.
2. **Hysteresis Deadband ($0 < C_{\text{current}} - C_{\text{desired}} \le \Delta_{\text{deadband}}$):** Holds $C_{\text{rec}} = C_{\text{current}}$ to avoid oscillating by 1 unit.
3. **Sustained Low-Demand Cooldown ($C_{\text{desired}} < C_{\text{current}}$):** Increments `low_demand_streak`. Warm concurrency is held at $C_{\text{current}}$ until `low_demand_streak` reaches `scale_down_cooldown_windows` (default `3`), after which scale-down is rate-limited to at most `max_scale_down_fraction` (default `35%`) per window.

---

## 6. Discrete-Time Scaling Simulator & Cold-Start Proxy

`src/simulator.py` replays the held-out test workload across three policies under identical capacity bounds $[C_{\min}, C_{\max}]$:
- **A. Fixed Capacity (`fixed`):** Constant warm concurrency pool across all windows.
- **B. Reactive (`reactive`):** Sizes warm concurrency for window $T_i$ using only observed demand from completed window $T_{i - \text{delay}}$ ($\text{delay} \ge 1$, zero look-ahead).
- **C. Predictive (`predictive`):** Pre-warms concurrency for window $T_i$ using the causal forecast $\hat{N}_{T_i}$ issued $h$ steps earlier at $t_i = T_i - h$.

### Cold-Start Proxy Definition
We **do not** assume that every excess invocation causes a cold start. Once a new sandbox initializes during a 60-second window, it stays warm and serves subsequent sequential invocations within that window:
1. Required peak concurrent sandboxes in window $\tau$:
   $$C_{\text{req}, \tau} = \left\lceil L_{\text{avg}, \tau} + 0.75\sqrt{L_{\text{avg}, \tau}} \right\rceil$$
2. Newly initialized cold sandboxes (bounded by $C_{\max}$):
   $$\Delta C_{\text{cold}, \tau} = \max\left(0, \min(C_{\text{req}, \tau}, C_{\max}) - C_{\text{warm}, \tau}\right)$$
3. Invocations exposed to cold-start initialization latency ($t_{\text{init}} = 350\text{ ms}$):
   $$N_{\text{cold\_exposed}, \tau} = \min\left(N_\tau, \text{round}\left(\Delta C_{\text{cold}, \tau} \times \max\left(1.0, \frac{t_{\text{init}}}{d_{\text{ms}, \tau}}\right)\right)\right)$$
4. **Cold-Start Exposure Rate (%):** Defined with `total_invocations` as the denominator:
   $$\text{Cold-Start Exposure Rate (\%)} = 100 \times \frac{\sum_\tau N_{\text{cold\_exposed}, \tau}}{\sum_\tau N_\tau}$$

---

## 7. Observed Evaluation Results (Held-Out Test Split)

Running `python -m src.evaluation` on the reproducible 2,880-minute synthetic workload (`seed=42`, 430 held-out test windows, 113,189 total test invocations, $h=1$, `safety_factor=1.25`, bounds `[1, 50]`) produces:

### 7.1 Forecast Accuracy (Test Split, $h = 1$)
| Forecasting Model | Test MAE (invocations/min) | Test RMSE (invocations/min) |
| :--- | :---: | :---: |
| **Baseline: 3-Step Rolling Mean** | `46.02` | `72.33` |
| **Baseline: Last Observation (Naive)** | `29.80` | `44.63` |
| **Random Forest Regressor (Causal Features)** | **`20.72`** | **`31.35`** |

### 7.2 Scaling Policy Comparison (Test Split)
| Strategy | Cold-Start Sandboxes (Proxy) | Cold-Exposed Invocations | Cold-Start Exposure Rate (%) | Avg Warm Concurrency | Avg Idle Concurrency | Capacity Utilization (%) | Concurrency Shortfall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fixed (`4` units)** | `274` | `274` | `0.242%` | `4.000` | `1.002` | `74.94%` | `274` |
| **Reactive (1-step delay)** | `128` | `128` | `0.113%` | `3.612` | `0.274` | `92.40%` | `128` |
| **Predictive (Baseline RM)** | `38` | `38` | `0.034%` | `4.298` | `0.751` | `82.52%` | `38` |
| **Predictive (Random Forest)** | **`12`** | **`12`** | **`0.011%`** | `4.388` | `0.781` | `82.19%` | **`12`** |

### Key Trade-Offs & Limitations
- **Cold-Start Reduction vs. Idle Headroom:** Predictive (Random Forest) reduces simulated cold-start sandbox initializations by **90.6%** compared to Reactive (`12` vs. `128`) and **95.6%** compared to Fixed (`12` vs. `274`), while maintaining higher utilization (`82.19%`) and lower idle concurrency (`0.781` vs. `1.002`) than Fixed provisioning. However, because Predictive pre-warms ahead of ramps and applies cooldown hysteresis on ramp-down, it provisions slightly higher average warm concurrency (`4.388` vs. `3.612`) than Reactive.
- **Unpredictable Step-Change Spikes:** When a sudden burst occurs without precursor momentum or periodic regularity, forecast errors increase and a predictive policy can temporarily under-provision on the first burst window or over-provision if a predicted burst fails to materialize.

---

## 8. Installation & Quickstart Guide

### 8.1 Python Backend Setup

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS (Bash/Zsh):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 8.2 Step-by-Step Execution Commands

All Python commands should be executed from the project root directory:

1. **Generate Reproducible Sample Workload Data (`data/workload.csv`):**
   ```bash
   python -m src.generate_workload --output data/workload.csv --minutes 2880 --base-duration-ms 420 --seed 42
   ```

2. **Train Baseline and Random Forest Forecasting Models (`models/rf_demand_model.joblib`):**
   ```bash
   python -m src.train_model --data data/workload.csv --window-size 1min --primary-horizon 1 --seed 42
   ```

3. **Run End-to-End Evaluation Pipeline (`models/evaluation_report.json`):**
   ```bash
   python -m src.evaluation --data data/workload.csv --horizon 1 --safety-factor 1.25 --min-concurrency 1 --max-concurrency 50
   ```

4. **Run Automated Pytest Suite:**
   ```bash
   python -m pytest -v
   ```

5. **Start the FastAPI REST Backend (Terminal 1):**
   ```bash
   python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
   ```
   - Open Swagger UI documentation at: `http://127.0.0.1:8000/docs`

6. **Start the React + Vite + Tailwind + Plotly.js Dashboard (Terminal 2):**
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
   - Open the interactive observability dashboard at: `http://localhost:5173`

---

## 9. FastAPI Endpoints & Example Requests

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/health` | Returns API health, active telemetry source, and loaded model horizons. |
| `GET` | `/api/telemetry` | Returns validated, time-window aggregated telemetry records and summary stats. |
| `POST` | `/api/telemetry/upload` | Uploads and strictly validates a custom CSV workload file (`multipart/form-data`). |
| `POST` | `/api/telemetry/generate` | Generates synthetic workload telemetry with custom parameters and retrains models. |
| `POST` | `/api/telemetry/reset` | Resets active telemetry dataset back to default `data/workload.csv`. |
| `POST` | `/api/predict` | Forecasts future invocation demand and computes concurrency series in Python. |
| `POST` | `/api/recommend` | Computes single-step bounded Little's Law concurrency recommendation with hysteresis. |
| `POST` | `/api/simulate` | Runs the 3-way scaling simulator (`fixed`, `reactive`, `predictive`). |
| `GET` | `/api/evaluation` | Returns forecast MAE/RMSE, regime breakdown, feature importances & policy table. |

### Example `POST /api/recommend` Request
```bash
curl -X POST "http://127.0.0.1:8000/api/recommend" \
  -H "Content-Type: application/json" \
  -d '{
    "predicted_invocations": 360.0,
    "avg_duration_ms": 420.0,
    "window_seconds": 60.0,
    "horizon_steps": 1,
    "safety_factor": 1.25,
    "min_concurrency": 1,
    "max_concurrency": 50,
    "current_concurrency": 3,
    "low_demand_streak": 0,
    "rolling_std_invocations": 25.0,
    "growth_rate": 0.20,
    "enable_burst_adjustment": true
  }'
```

---

## 10. Troubleshooting

- **`Cannot reach FastAPI backend at http://127.0.0.1:8000` in React UI:** Make sure the FastAPI server is running in a terminal via `python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload`.
- **CSV Upload Validation Error in Dashboard:** Ensure your uploaded CSV contains `timestamp`, `invocations`, and `avg_duration_ms`, has no duplicate or unsorted timestamps, has non-negative invocations ($\ge 0$), and has strictly positive execution durations ($> 0$).
- **`pytest` command not on PATH on Windows:** Run `python -m pytest -v` to invoke Pytest directly through your active Python interpreter.

---

## 11. Optional Future AWS Lambda / CloudWatch Read-Only Integration

This prototype intentionally operates offline without cloud credentials. For future research extensions connecting to real telemetry:
1. **Read-Only Telemetry Ingestion (`boto3` CloudWatch GetMetricData):** Query AWS/Lambda `Invocations`, `Duration` (Average and p95), and `ConcurrentExecutions` at 60-second granularity, exporting to the standard `timestamp,invocations,avg_duration_ms,p95_duration_ms` CSV schema.
2. **Advisory-Only Mode by Default:** Feed exported CloudWatch CSVs into `src/predict_demand.py` and `src/recommend_concurrency.py` to audit hypothetical Application Auto Scaling policies offline before ever enabling `put_provisioned_concurrency_config` in a staging environment.
