/**
 * REST API Client for Warm Lambda AI FastAPI Backend.
 *
 * All demand forecasting, Little's Law concurrency sizing, hysteresis state transitions,
 * discrete-time scaling simulation, and CSV validation execute strictly in the Python
 * backend. This module only performs HTTP requests and error extraction.
 */

const API_BASE = import.meta.env.VITE_API_BASE_URL || "";

async function requestJson(path, options = {}) {
  const url = `${API_BASE}${path}`;
  let response;
  try {
    response = await fetch(url, options);
  } catch (networkErr) {
    // Fallback to direct localhost:8000 if Vite proxy is bypassed
    if (!API_BASE) {
      try {
        response = await fetch(`http://127.0.0.1:8000${path}`, options);
      } catch {
        throw new Error(
          "Cannot reach FastAPI backend at http://127.0.0.1:8000. Ensure `python -m uvicorn api.main:app --port 8000` is running."
        );
      }
    } else {
      throw new Error(`Network error communicating with backend: ${networkErr.message}`);
    }
  }

  if (!response.ok) {
    let errorDetail = `HTTP ${response.status} (${response.statusText})`;
    try {
      const errBody = await response.json();
      if (typeof errBody.detail === "string") {
        errorDetail = errBody.detail;
      } else if (Array.isArray(errBody.detail)) {
        errorDetail = errBody.detail
          .map((e) => `${(e.loc || []).slice(1).join(".")}: ${e.msg}`)
          .join("; ");
      }
    } catch {
      // keep status text
    }
    throw new Error(errorDetail);
  }

  return response.json();
}

export async function fetchHealth() {
  return requestJson("/health");
}

export async function fetchTelemetry({ limit = 200, windowSize = "1min" } = {}) {
  const params = new URLSearchParams({
    limit: String(limit),
    window_size: windowSize,
  });
  return requestJson(`/api/telemetry?${params.toString()}`);
}

export async function uploadWorkloadCsv(file) {
  const formData = new FormData();
  formData.append("file", file);
  return requestJson("/api/telemetry/upload", {
    method: "POST",
    body: formData,
  });
}

export async function generateSyntheticWorkload({
  nMinutes = 2880,
  baseDurationMs = 420.0,
  seed = 42,
} = {}) {
  return requestJson("/api/telemetry/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      n_minutes: Number(nMinutes),
      base_duration_ms: Number(baseDurationMs),
      seed: Number(seed),
    }),
  });
}

export async function resetWorkloadSource() {
  return requestJson("/api/telemetry/reset", {
    method: "POST",
  });
}

export async function fetchPredictions(config) {
  return requestJson("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      horizon_steps: Number(config.horizonSteps),
      window_size: config.windowSize,
      model_type: config.modelType,
      recent_limit: Number(config.recentLimit),
      eval_test_split_only: true,
      safety_factor: Number(config.safetyFactor),
      min_concurrency: Number(config.minConcurrency),
      max_concurrency: Number(config.maxConcurrency),
      enable_burst_adjustment: Boolean(config.enableBurstAdjustment),
      scale_down_cooldown_windows: Number(config.cooldownWindows),
      hysteresis_deadband: Number(config.hysteresisDeadband),
    }),
  });
}

export async function fetchSimulation(config) {
  const payload = {
    horizon_steps: Number(config.horizonSteps),
    window_size: config.windowSize,
    model_type: config.modelType,
    safety_factor: Number(config.safetyFactor),
    min_concurrency: Number(config.minConcurrency),
    max_concurrency: Number(config.maxConcurrency),
    enable_burst_adjustment: Boolean(config.enableBurstAdjustment),
    scale_down_cooldown_windows: Number(config.cooldownWindows),
    hysteresis_deadband: Number(config.hysteresisDeadband),
    reactive_delay_windows: Number(config.reactiveDelayWindows || 1),
    eval_test_split_only: true,
    timeline_limit: Number(config.recentLimit),
  };
  if (config.useCustomFixed && config.fixedConcurrency !== null) {
    payload.fixed_concurrency = Number(config.fixedConcurrency);
  }
  return requestJson("/api/simulate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function fetchEvaluation(config) {
  const params = new URLSearchParams({
    horizon_steps: String(config.horizonSteps),
    window_size: config.windowSize,
    safety_factor: String(config.safetyFactor),
    min_concurrency: String(config.minConcurrency),
    max_concurrency: String(config.maxConcurrency),
    enable_burst_adjustment: String(Boolean(config.enableBurstAdjustment)),
    scale_down_cooldown_windows: String(config.cooldownWindows),
  });
  if (config.useCustomFixed && config.fixedConcurrency !== null) {
    params.set("fixed_concurrency", String(config.fixedConcurrency));
  }
  return requestJson(`/api/evaluation?${params.toString()}`);
}

export async function fetchSingleRecommendation(payload) {
  return requestJson("/api/recommend", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}
