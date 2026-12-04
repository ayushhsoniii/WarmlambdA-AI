 # Warm Lambda AI — Complete Beginner's Guide

> **Who is this guide for?**  
> This document explains **Warm Lambda AI** in plain, everyday language for readers who do not have a background in cloud computing, machine learning, or serverless systems. By the end of this guide, you will understand **the problem**, **why existing solutions struggle**, **how our solution works**, **how the project folders are organized**, and **what every single file in the codebase does**.

---

## 1. The Problem: Why Do Cloud Apps Suddenly Freeze?

### What is "Serverless Computing" (e.g., AWS Lambda)?
Traditionally, if a company wanted to run a website or mobile app, they had to rent cloud computers (**servers**) and keep them turned on 24 hours a day, 7 days a week—even at 3:00 AM when nobody was using the app.

To solve this waste, cloud providers like Amazon (AWS Lambda), Google, and Microsoft invented **Serverless Computing**. With Serverless:
- You only give the cloud provider your code.
- When **zero users** are using your app, **zero servers** are running, and you pay **\$0**.
- The exact millisecond a user clicks a button on your app, the cloud provider spins up a tiny mini-server (called a **container** or **worker**), runs your code, and shuts it down when finished.

### The Catch: The "Cold Start" Problem
Imagine running a **coffee shop** with a strange rule: to save wages, you keep the shop locked and dark with the espresso machine unplugged whenever no customers are inside.

1. **A customer walks in (Request #1):** Before making coffee, the barista has to unlock the door, turn on the lights, plug in the espresso machine, and wait for the water to boil. This extra setup delay is called a **Cold Start**. The customer waits **3 minutes** instead of **15 seconds**.
2. **A second customer walks in right after (Request #2):** Since the espresso machine is already hot and ready, this customer gets their coffee in **15 seconds**. This is called a **Warm Start**.
3. **100 customers arrive at once (A Traffic Burst):** If you only have 1 warm espresso machine ready, the other 99 customers have to wait while 99 new machines are unpacked, plugged in, and heated up from scratch!

In cloud computing:
- A **Warm Start** takes milliseconds (e.g., `50ms – 300ms`).
- A **Cold Start** can add hundreds of milliseconds or several seconds of extra delay while the cloud downloads your code, starts Python/Java, and connects to databases.
- For payment apps, e-commerce checkouts, or live dashboards, this sudden delay frustrates users and causes timeouts.

---

## 2. Existing Solutions (And Why They Fall Short)

Today, cloud engineers usually choose between three standard approaches. Each has a major flaw:

```mermaid
flowchart LR
    subgraph S1["1. Purely Reactive Scaling (Default)"]
        R1["Wait for users to arrive"] --> R2["Start booting new servers AFTER rush begins"] --> R3["Result: Cheap, but users suffer Cold Starts during spikes"]
    end
    subgraph S2["2. Fixed Warm Capacity (Always-On)"]
        F1["Keep 40 servers warm 24/7"] --> F2["Ready for daytime peaks"] --> F3["Result: Fast, but wastes huge money at night"]
    end
    subgraph S3["3. Simple Timers (Cron Rules)"]
        T1["Turn on servers at 9:00 AM every day"] --> T2["Blind to surprise flash sales or holidays"] --> T3["Result: Breaks whenever real life changes"]
    end
```

| Existing Approach | Coffee Shop Analogy | Pros | Cons (Why It Fails) |
| :--- | :--- | :--- | :--- |
| **1. Purely Reactive Scaling** *(Cloud Default)* | Only hire & wake up baristas *after* a long line forms at the counter. | Lowest idle bill; zero waste at night. | **Too slow.** By the time new servers finish booting, the traffic spike has already hit and users experienced lag. |
| **2. Fixed Provisioned Concurrency** *(Static Always-On)* | Pay 30 baristas to stand at the counter 24 hours a day, even at 3:00 AM. | Very low cold starts during normal hours. | **Massive waste of money.** Most of the paid capacity sits completely idle during quiet hours, yet still fails if a spike needs 50 servers. |
| **3. Static Schedule Timers** | Schedule extra baristas only from 9 AM to 5 PM Monday–Friday. | Easy to configure. | **Cannot adapt.** Fails completely during surprise viral events, breaking news, flash sales, or shifting traffic patterns. |

---

## 3. Our Solution: Warm Lambda AI

**Warm Lambda AI** is an intelligent, predictive controller that acts like a **smart store manager with a weather radar**. Instead of waiting for a crowd to show up (Reactive) or paying workers to stand around all night (Fixed), it **predicts how many users will arrive in the next few minutes** and pre-warms the exact number of servers needed *before* the users click!

```mermaid
flowchart LR
    A["1. Observe Recent Traffic\n(Past 1–15 mins)"] --> B["2. AI Demand Forecaster\n(Random Forest ML Model)"]
    B --> C["3. Physics / Queueing Math\n(Little's Law + Safety Buffer)"]
    C --> D["4. Smart Hysteresis Guard\n(Scale up fast, scale down gently)"]
    D --> E["5. Pre-Warm Cloud Capacity\n(Ready BEFORE users arrive!)"]
```

### How Our Solution Works in 4 Simple Steps

#### Step 1: Watch the Traffic & Spot Patterns (Feature Engineering)
Every minute, our system looks at recent activity—without ever "cheating" or peeking into the future:
- How many users clicked in the last 1 minute? 5 minutes? 15 minutes?
- Is traffic currently speeding up or slowing down? (Growth rate)
- How bouncy or unstable is the traffic right now? (Rolling variability)
- What time of day is it? (Morning rush vs. midnight quiet period)
- How long does each request take to finish? (Average execution duration)

#### Step 2: Predict Near-Future Demand (Machine Learning)
We feed those clues into a **Random Forest Machine Learning model** (`RandomForestRegressor`—a team of 150 decision trees that vote on the most likely outcome).
- The model predicts: *"In the next 5 minutes, we expect **180 requests per minute**."*
- We also compare our AI model against a simple **Rolling Average Baseline** to prove that Machine Learning actually adds value.

#### Step 3: Convert "Predicted Requests" into "Servers Needed" (Little's Law)
Knowing that 180 users per minute are coming doesn't immediately tell you how many servers you need. What if each server finishes a job in 0.2 seconds? Then **one single server** can handle many users one after another!

To calculate the exact number of simultaneous servers needed, we use a famous mathematical formula from queueing theory called **Little's Law**:

$$\text{Servers Needed} = \text{Arrival Rate (requests per second)} \times \text{Time per Request (seconds)}$$

- **Example:** If **3 users arrive every second**, and each user's task takes **0.5 seconds**, then on average $3 \times 0.5 = 1.5$ tasks are running at the exact same moment.
- We then multiply by a **Safety Factor** (e.g., `1.25x` extra cushion) and add a **Burst Buffer** if traffic has been spiky, rounding up so we always have a safe number of warm servers ready.

#### Step 4: Scale Up Fast, Scale Down Slowly (Asymmetric Hysteresis)
What if traffic drops for just 60 seconds and then surges again? If we immediately shut down our warm servers during that 1-minute dip, we will get hit by Cold Starts 60 seconds later!
- **Fast Scale-Up:** When our AI predicts a spike, we add warm servers **immediately**.
- **Gentle Scale-Down (Cooldown Window):** When traffic drops, our engine waits for a configurable cooldown period (e.g., 3 consecutive quiet minutes) and steps capacity down gradually so we never get caught off guard by a double-wave burst.

---

## 4. Project Folder Structure

Here is the complete layout of the `d:\Desktop\WarmlambdA AI` repository and how the folders are organized:

```text
WarmlambdA AI/
│
├── data/                                  # 1. TELEMETRY DATA STORAGE
│   └── workload.csv                       # 48-hour (2,880-minute) serverless traffic dataset
│
├── src/                                   # 2. CORE PYTHON AI & SIMULATION ENGINE
│   ├── __init__.py                        # Marks src/ as a Python package
│   ├── generate_workload.py               # Creates realistic synthetic cloud traffic data
│   ├── preprocess.py                      # Cleans data & builds ML features (lags, rolling stats)
│   ├── train_model.py                     # Trains & saves the Random Forest ML model
│   ├── predict_demand.py                  # Loads the saved model & predicts future traffic
│   ├── recommend_concurrency.py           # Applies Little's Law + safety rules to pick server count
│   ├── simulator.py                       # Replays traffic to test Fixed vs Reactive vs Predictive
│   └── evaluation.py                      # Runs end-to-end benchmarks & prints scorecards
│
├── models/                                # 3. SAVED MACHINE LEARNING MODELS
│   └── rf_demand_forecaster.joblib        # Trained Random Forest model & metadata saved to disk
│
├── api/                                   # 4. BACKEND WEB SERVER (FastAPI)
│   ├── __init__.py                        # Marks api/ as a Python package
│   └── main.py                            # REST API endpoints (/health, /predict, /simulate, etc.)
│
├── frontend/                              # 5. INTERACTIVE WEB DASHBOARD (React + Vite + Tailwind)
│   ├── index.html                         # Main HTML shell for the browser
│   ├── package.json                       # JavaScript libraries (React, Plotly.js, Lucide icons)
│   ├── vite.config.js                     # Frontend server & API proxy settings
│   ├── tailwind.config.js                 # Dark-mode styling theme configuration
│   └── src/
│       ├── main.jsx                       # React startup entry point
│       ├── index.css                      # Global dark-mode styles & scrollbars
│       ├── api.js                         # Connects the React UI to the Python FastAPI backend
│       ├── App.jsx                        # Full cloud-observability dashboard screen & charts
│       └── components/
│           └── KpiCard.jsx                # Reusable metric summary card at the top of the UI
│
├── tests/                                 # 6. AUTOMATED QUALITY TESTS (Pytest — 28 tests)
│   ├── test_preprocessing.py              # Tests data validation, feature math, & zero leakage
│   ├── test_prediction.py                 # Tests Baseline & Random Forest model predictions
│   ├── test_recommendation.py             # Tests Little's Law, bounds, & scale-down cooldowns
│   └── test_simulator.py                  # Tests the simulator & all FastAPI web endpoints
│
├── requirements.txt                       # List of required Python libraries
├── README.md                              # Technical documentation & setup instructions
└── PROJECT_EXPLAINED_FOR_BEGINNERS.md     # This beginner-friendly guide!
```

---

## 5. Detailed Guide to Every File in the Project

Below is a plain-English explanation of every file in the project, what its job is, and how it fits into the bigger picture.

---

### Folder 1: `data/` — The Traffic Dataset

#### 📄 [data/workload.csv](file:///d:/Desktop/WarmlambdA%20AI/data/workload.csv)
- **What it is:** A spreadsheet (CSV file) containing **2,880 rows**—representing every single minute across a full **48-hour period** of serverless cloud traffic.
- **What columns are inside:**
  - `timestamp`: The exact minute (e.g., `2025-05-01T00:00:00Z`).
  - `invocations`: How many users triggered the cloud function during that minute.
  - `avg_duration_ms`: How long each request took to run on average (in milliseconds).
  - `burst_flag`: `1` if a sudden traffic spike happened in that minute, or `0` during normal traffic.
  - `regime`: A human-readable label for the traffic pattern (`quiet`, `regular`, `ramp_up`, `ramp_down`, or `burst`).

---

### Folder 2: `src/` — The Brain of the System (Python Backend Logic)

#### 📄 [src/generate_workload.py](file:///d:/Desktop/WarmlambdA%20AI/src/generate_workload.py)
- **What it does:** Creates realistic serverless workload data (`workload.csv`) and checks any uploaded CSV file for errors.
- **Why we need it:** Since we don't want users to need a paid Amazon Web Services account just to run this project, this script simulates realistic cloud traffic containing:
  - Quiet overnight periods (1:00 AM – 5:00 AM),
  - Gradual morning ramp-ups and evening ramp-downs,
  - Daily business-hour rhythms, and
  - Sudden, sharp traffic bursts (flash crowds).
- **Safety checks included:** If someone uploads a broken CSV file (missing dates, negative request counts, out-of-order timestamps, or duplicate rows), `load_and_validate_csv()` catches the error immediately and explains what is wrong instead of crashing silently.

#### 📄 [src/preprocess.py](file:///d:/Desktop/WarmlambdA%20AI/src/preprocess.py)
- **What it does:** Prepares raw minute-by-minute traffic logs so the Machine Learning model can learn from them.
- **How it works:**
  1. **Resampling:** Groups data into clean time windows (default: 1 minute).
  2. **Feature Engineering (Creating Clues):** Turns raw counts into 18 smart clues (features), such as past traffic lags (`lag_1` to `lag_15`), rolling 3/5/15-minute averages, rolling traffic volatility, traffic growth speed, concurrency pressure, and cyclical clock features (`hour_sin`, `hour_cos` so the model knows `23:59` and `00:00` are right next to each other).
  3. **Zero Future Leakage:** Ensures the model only sees clues from the **past and present** (`<= t`) when predicting future traffic (`t + horizon`).
  4. **Chronological Splitting:** Splits the 48 hours of data in strict time order—first **60%** for Training, next **20%** for Validation, and final **20%** for Testing—so the model is tested on truly unseen future hours.

#### 📄 [src/train_model.py](file:///d:/Desktop/WarmlambdA%20AI/src/train_model.py)
- **What it does:** Trains our Machine Learning model and grades its accuracy against a simple baseline.
- **How it works:**
  - Builds two forecasters:
    1. **Rolling Average Baseline (`BaselineForecaster`):** A simple rule that guesses future traffic will equal the average of the last 5 minutes.
    2. **Random Forest Model (`RandomForestDemandForecaster`):** An ensemble of 150 decision trees trained on all 18 historical features.
  - Grades both models on unseen future test data using **MAE** (Mean Absolute Error—average miss per minute) and **RMSE** (Root Mean Squared Error—penalizes big misses during bursts).
  - Saves the trained model and its feature importance scores to `models/rf_demand_forecaster.joblib`.

#### 📄 [src/predict_demand.py](file:///d:/Desktop/WarmlambdA%20AI/src/predict_demand.py)
- **What it does:** Acts as the live prediction service (`DemandPredictor`).
- **Why it is separate from `train_model.py`:** Training a model takes time and only happens occasionally. Making predictions needs to happen in milliseconds whenever the API or dashboard asks for a forecast.
- **Built-in Fallback:** If the trained `.joblib` model file hasn't been created yet or was built for a different forecast horizon, `DemandPredictor` automatically trains a fresh model on the fly so the system never crashes.

#### 📄 [src/recommend_concurrency.py](file:///d:/Desktop/WarmlambdA%20AI/src/recommend_concurrency.py)
- **What it does:** Translates predicted user traffic into a safe, bounded **warm server recommendation**.
- **How it works:**
  1. Converts predicted requests-per-minute into requests-per-second ($\hat{\lambda}$).
  2. Multiplies by average execution duration in seconds ($W$) using **Little's Law** ($L = \hat{\lambda} \times W$) to find the average number of simultaneously running requests.
  3. Multiplies by your chosen **Safety Factor** (e.g., `1.25x`).
  4. Adds an optional **Burst Buffer** based on recent traffic volatility.
  5. Applies **Asymmetric Hysteresis**: scales up immediately if more servers are needed, or waits for the cooldown timer (`scale_down_cooldown_windows`) before reducing warm servers.
  6. Clamps the final number safely between your `min_concurrency` and `max_concurrency` limits.

#### 📄 [src/simulator.py](file:///d:/Desktop/WarmlambdA%20AI/src/simulator.py)
- **What it does:** Runs a fair, minute-by-minute digital twin simulation comparing three scaling strategies side by side on the exact same traffic:
  1. **Strategy A — Fixed Capacity:** Keeps a constant number of warm servers running all day and night.
  2. **Strategy B — Reactive Scaling:** Adjusts server count based only on *last minute's* traffic (always 1 step behind sudden bursts).
  3. **Strategy C — Predictive Scaling (Warm Lambda AI):** Uses our ML forecast made *before* the window starts, plus Little's Law and hysteresis cooldowns.
- **What it measures:** For every single minute, it calculates peak concurrent demand, how many warm servers were ready, how many **Cold Starts** occurred when demand exceeded warm servers, and how many warm servers sat **Idle (wasted)**.

#### 📄 [src/evaluation.py](file:///d:/Desktop/WarmlambdA%20AI/src/evaluation.py)
- **What it does:** Runs the entire pipeline from start to finish and produces the final scorecard comparing forecast accuracy (Baseline vs. Random Forest) and scaling performance (Fixed vs. Reactive vs. Predictive).
- **When to use it:** You can run `python -m src.evaluation` in your terminal at any time to see the complete academic benchmark table printed in clean text.

---

### Folder 3: `models/` — Saved AI Artifacts

#### 📄 [models/rf_demand_forecaster.joblib](file:///d:/Desktop/WarmlambdA%20AI/models/rf_demand_forecaster.joblib)
- **What it is:** The saved binary file created by `joblib` after training the Random Forest model. It stores the trained decision trees, feature list, forecast horizon, and validation metrics so the FastAPI server can load the brain instantly upon startup.

---

### Folder 4: `api/` — The FastAPI REST Backend

#### 📄 [api/main.py](file:///d:/Desktop/WarmlambdA%20AI/api/main.py)
- **What it does:** Wraps all the Python logic inside `src/` into a fast web server with clean REST API endpoints that any frontend browser or external tool can call.
- **Key Endpoints:**
  - `GET /health`: Checks if the server, dataset, and trained ML model are healthy.
  - `GET /api/telemetry`: Returns recent workload history and summary stats for the dashboard.
  - `POST /api/predict`: Generates demand forecasts (`Baseline` vs. `RandomForest`) for any chosen horizon (1–30 mins).
  - `POST /api/recommend`: Calculates a single concurrency recommendation with step-by-step Little's Law metadata.
  - `POST /api/simulate`: Runs the 3-way simulator (`Fixed` vs. `Reactive` vs. `Predictive`) with custom slider settings from the UI.
  - `GET /api/evaluation`: Returns full accuracy metrics, feature importances, and regime-by-regime error breakdowns.
  - `POST /api/workload/generate`: Generates a brand-new synthetic dataset with custom seed/duration.
  - `POST /api/workload/upload`: Validates and loads a user-uploaded `.csv` file.

---

### Folder 5: `frontend/` — The React + Tailwind + Plotly Dashboard

#### 📄 [frontend/src/api.js](file:///d:/Desktop/WarmlambdA%20AI/frontend/src/api.js)
- **What it does:** Contains the JavaScript helper functions (`fetchEvaluation`, `runSimulation`, `generateWorkload`, `uploadWorkloadCsv`, etc.) that send HTTP requests from the browser to the FastAPI backend.

#### 📄 [frontend/src/App.jsx](file:///d:/Desktop/WarmlambdA%20AI/frontend/src/App.jsx)
- **What it does:** The main user interface of **Warm Lambda AI**. It displays:
  - A **Left Control Sidebar** where you can adjust sliders (Forecast Horizon, Safety Factor, Min/Max Concurrency, Fixed Baseline Capacity, Cooldown Windows, Burst Buffer) or upload/generate datasets.
  - **6 Top KPI Cards** showing Total Invocations, ML Forecast Accuracy (MAE/RMSE), Predictive Cold-Start Rate, Warm Capacity Utilization, and Idle Waste Reduction.
  - **4 Interactive Tabs** with zoomable Plotly charts:
    1. *Overview & Demand Forecast* (Actual vs. ML Predicted vs. Baseline + Little's Law formula banner).
    2. *Concurrency Sizing Engine* (Recommended Warm Pool vs. Actual Peak Demand & Average Little's Law Demand).
    3. *Strategy Simulator* (Side-by-side comparison table and charts for Fixed vs. Reactive vs. Predictive scaling).
    4. *Model Diagnostics* (Feature Importance bar chart, error by traffic regime, and raw telemetry table).
- **Important Design Rule:** The frontend performs **zero** math or ML calculations on its own—every single number and chart comes directly from the Python backend via REST APIs.

#### 📄 [frontend/src/components/KpiCard.jsx](file:///d:/Desktop/WarmlambdA%20AI/frontend/src/components/KpiCard.jsx)
- **What it does:** Renders each of the 6 dark-mode summary metric cards at the top of the dashboard with color-coded icons and subtitles.

---

### Folder 6: `tests/` — Automated Verification Suite (28 Tests)

- 📄 [tests/test_preprocessing.py](file:///d:/Desktop/WarmlambdA%20AI/tests/test_preprocessing.py): Verifies that corrupt CSV data is rejected, time windows aggregate properly, chronological splits don't overlap, and future target values never leak into past features.
- 📄 [tests/test_prediction.py](file:///d:/Desktop/WarmlambdA%20AI/tests/test_prediction.py): Verifies that both the Baseline and Random Forest models train, save, load, and output non-negative predictions even on tiny datasets.
- 📄 [tests/test_recommendation.py](file:///d:/Desktop/WarmlambdA%20AI/tests/test_recommendation.py): Verifies Little's Law math, safety factor multipliers, `min`/`max` bounds, invalid input rejection (`NaN`, negative numbers), immediate scale-up, and delayed scale-down hysteresis.
- 📄 [tests/test_simulator.py](file:///d:/Desktop/WarmlambdA%20AI/tests/test_simulator.py): Verifies that the simulator produces identical results when given the same seed, prevents look-ahead cheating, and tests all FastAPI endpoints (`/health`, `/api/predict`, `/api/recommend`, `/api/simulate`, `/api/evaluation`).

---

## 6. Complete Project Workflow (How Everything Connects)

Here is how data flows through the entire system from start to finish when you use the app:

```mermaid
sequenceDiagram
    autonumber
    actor User as User (Browser Dashboard)
    participant UI as React Frontend (App.jsx)
    participant API as FastAPI Server (api/main.py)
    participant Prep as Preprocessor (preprocess.py)
    participant ML as AI Forecaster (predict_demand.py)
    participant Rec as Sizing Engine (recommend_concurrency.py)
    participant Sim as Simulator (simulator.py)

    User->>UI: Adjusts sliders (e.g. Horizon = 5m, Safety = 1.25x) & clicks "Run"
    UI->>API: POST /api/simulate + POST /api/predict
    API->>Prep: Load workload.csv & compute 18 historical lag/rolling features
    Prep-->>API: Chronological feature matrix (Train / Val / Held-Out Test)
    API->>ML: Predict future invocation arrival rate (Random Forest vs Baseline)
    ML-->>API: Predicted arrivals per minute
    API->>Rec: Apply Little's Law (Arrival Rate × Duration × Safety + Hysteresis)
    Rec-->>API: Bounded Warm Concurrency Recommendation per window
    API->>Sim: Replay Held-Out Test Window across Fixed, Reactive, & Predictive policies
    Sim-->>API: Cold-start counts, utilization %, idle waste, & minute-by-minute timeline
    API-->>UI: JSON response with all metrics & time-series arrays
    UI-->>User: Renders interactive Plotly charts & KPI scorecards
```

### Summary of the 6-Step Workflow

1. **Step 1 — Data Ingestion (`generate_workload.py`):**  
   The system either generates a realistic 48-hour serverless traffic log (`data/workload.csv`) or validates a CSV file uploaded by the user.
2. **Step 2 — Feature Engineering (`preprocess.py`):**  
   Raw timestamps and invocation counts are grouped into 1-minute windows. For each minute, 18 historical clues (past lags, rolling averages, volatility, growth rate, and time-of-day sine/cosine waves) are calculated using strictly past information.
3. **Step 3 — Demand Forecasting (`train_model.py` & `predict_demand.py`):**  
   The dataset is split chronologically (60% train, 20% validation, 20% test). The Random Forest model learns traffic patterns from the first 80% and predicts how many requests will arrive $h$ minutes ahead on the unseen final 20%.
4. **Step 4 — Concurrency Sizing (`recommend_concurrency.py`):**  
   Each forecast is converted into required warm server instances using Little's Law ($L = \lambda \times W$), scaled by the user's safety margin and volatility buffer, and smoothed using fast scale-up / cautious scale-down hysteresis rules.
5. **Step 5 — Multi-Policy Simulation (`simulator.py` & `evaluation.py`):**  
   The simulator replays the unseen test traffic under **Fixed**, **Reactive**, and **Predictive** scaling strategies, tracking how many requests hit a Cold Start and how many warm servers sat idle.
6. **Step 6 — Interactive Visualization (`api/main.py` & `frontend/src/App.jsx`):**  
   The FastAPI server sends the results to the React + Plotly dashboard, where you can interactively tweak safety margins, horizons, and capacity bounds to see the trade-off between **Cold-Start Reduction** and **Cloud Cost Efficiency** in real time.

---

## 7. Quick Reference: How to Run the Project Locally

If you want to see the project in action on your computer, open two terminals in `d:\Desktop\WarmlambdA AI`:

### Terminal 1 — Run the Python Backend (FastAPI)
```powershell
# 1. (Optional) Regenerate sample workload data & retrain the ML model
python -m src.generate_workload
python -m src.train_model

# 2. (Optional) Run the 28 automated tests to verify everything works
python -m pytest -v

# 3. Start the FastAPI backend server on port 8000
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

### Terminal 2 — Run the Interactive Web Dashboard (React + Vite)
```powershell
cd frontend
npm run dev
```
Then open **`http://localhost:5173`** in your browser to explore the dashboard!
