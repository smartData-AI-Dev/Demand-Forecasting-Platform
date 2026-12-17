const charts = {};

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  setTimeout(() => el.classList.remove("show"), 2600);
}

async function api(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json();
}

function renderChart(canvasId, config) {
  if (typeof Chart === "undefined") return;
  if (charts[canvasId]) {
    charts[canvasId].destroy();
  }
  const ctx = document.getElementById(canvasId).getContext("2d");
  charts[canvasId] = new Chart(ctx, config);
}

// ==================== TABS ====================
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.remove("active");
      b.setAttribute("aria-selected", "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    btn.setAttribute("aria-selected", "true");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// ==================== ESS ====================
function renderESSSummary(summary) {
  const m = summary.metrics;
  document.getElementById("ess-kpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Model R&sup2; Score</div>
      <div class="kpi-value">${m.r2}</div>
      <div class="kpi-sub">${m.model_name || "Linear Regression"}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Mean Abs Error</div>
      <div class="kpi-value">${m.mae}</div>
      <div class="kpi-sub">Stems / day</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">RMSE</div>
      <div class="kpi-value">${m.rmse}</div>
      <div class="kpi-sub">Test set (${m.test_size} rows)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Synthetic Records</div>
      <div class="kpi-value">${m.records.toLocaleString()}</div>
      <div class="kpi-sub">5 flowers &times; 3 hubs</div>
    </div>
  `;

  const flowerSel = document.getElementById("ess-flower");
  const prevFlower = flowerSel.value;
  flowerSel.innerHTML = Object.keys(summary.catalog)
    .map((f) => `<option value="${f}">${f}</option>`)
    .join("");
  if (prevFlower) flowerSel.value = prevFlower;

  const hubSel = document.getElementById("ess-hub");
  const prevHub = hubSel.value;
  hubSel.innerHTML = summary.hubs.map((h) => `<option value="${h}">${h}</option>`).join("");
  if (prevHub) hubSel.value = prevHub;

  // Avg Demand vs Wastage chart
  renderChart("ess-flower-chart", {
    type: "bar",
    data: {
      labels: summary.flower_summary.map((r) => r.flower_type),
      datasets: [
        {
          label: "Avg Demand (stems)",
          data: summary.flower_summary.map((r) => r.actual_demand),
          backgroundColor: "#2563eb",
          borderRadius: 5,
        },
        {
          label: "Avg Wastage (stems)",
          data: summary.flower_summary.map((r) => r.prev_day_wastage),
          backgroundColor: "#f59e0b",
          borderRadius: 5,
        },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });

  // Feature Importance chart
  const topFeats = summary.feature_importance.slice(0, 8);
  renderChart("ess-importance-chart", {
    type: "bar",
    data: {
      labels: topFeats.map((f) => f.feature),
      datasets: [
        {
          label: "Importance",
          data: topFeats.map((f) => f.importance),
          backgroundColor: "#0ea5e9",
          borderRadius: 5,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
    },
  });

  // Sample rows table
  const cols = [
    "date",
    "flower_type",
    "hub",
    "is_special_event",
    "prev_day_sales",
    "prev_day_wastage",
    "wastage_rate",
    "actual_demand",
  ];
  const thead = `<thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead>`;
  const tbody = `<tbody>${summary.sample_rows
    .map((r) => `<tr>${cols.map((c) => `<td>${r[c]}</td>`).join("")}</tr>`)
    .join("")}</tbody>`;
  document.getElementById("ess-table").innerHTML = thead + tbody;
}

async function runESSPredict() {
  const fd = new FormData(document.getElementById("ess-form"));
  const payload = Object.fromEntries(fd.entries());
  ["day_of_week", "month", "is_special_event", "prev_day_sales", "prev_day_wastage"].forEach(
    (k) => (payload[k] = parseInt(payload[k], 10))
  );
  ["avg_temp_c", "rolling_7d_avg_sales", "safety_buffer_pct"].forEach(
    (k) => (payload[k] = parseFloat(payload[k]))
  );

  const res = await api("/api/ess/predict", {
    method: "POST",
    body: JSON.stringify(payload),
  });

  document.getElementById("ess-result").innerHTML = `
    <div class="result-box">
      <div class="label">Predicted Demand</div>
      <div class="val">${res.predicted_demand} stems</div>
    </div>
    <div class="result-box">
      <div class="label">Recommended PO</div>
      <div class="val" style="color: var(--primary)">${res.recommended_po_qty} stems</div>
    </div>
    <div class="result-box">
      <div class="label">Wastage Rate</div>
      <div class="val">${res.wastage_rate_pct}%</div>
    </div>
    <div class="result-box">
      <div class="label">Est. PO Cost</div>
      <div class="val">$${res.estimated_po_cost.toFixed(2)}</div>
    </div>
  `;

  renderChart("ess-forecast-chart", {
    type: "line",
    data: {
      labels: res.forecast_7d.map((d) => `${d.day_name} (${d.date.slice(5)})`),
      datasets: [
        {
          label: "Predicted Demand",
          data: res.forecast_7d.map((d) => d.predicted_demand),
          borderColor: "#2563eb",
          backgroundColor: "rgba(37,99,235,0.1)",
          fill: true,
          tension: 0.3,
        },
        {
          label: "Recommended PO",
          data: res.forecast_7d.map((d) => d.recommended_po),
          borderColor: "#16a34a",
          borderDash: [5, 4],
          tension: 0.3,
        },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });
}

document.getElementById("ess-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    await runESSPredict();
  } catch (err) {
    showToast(`ESS Error: ${err.message}`);
  }
});

document.getElementById("ess-retrain-btn").addEventListener("click", async () => {
  const num_days = parseInt(document.getElementById("ess-retrain-days").value, 10);
  const seed = parseInt(document.getElementById("ess-retrain-seed").value, 10);
  try {
    const res = await api("/api/ess/retrain", {
      method: "POST",
      body: JSON.stringify({ num_days, seed }),
    });
    renderESSSummary(res.summary);
    await runESSPredict();
    showToast(`ESS model retrained (R² = ${res.metrics.r2})`);
  } catch (err) {
    showToast(`Retrain failed: ${err.message}`);
  }
});

// ==================== HSS ====================
function renderHSSSummary(summary) {
  const m = summary.metrics;
  const dist = m.class_distribution;
  document.getElementById("hss-kpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Model Accuracy</div>
      <div class="kpi-value">${(m.accuracy * 100).toFixed(1)}%</div>
      <div class="kpi-sub">${m.model_name || "Logistic Regression"}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Macro F1 Score</div>
      <div class="kpi-value">${m.f1_macro}</div>
      <div class="kpi-sub">Balanced across 3 classes</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Synthetic Patients</div>
      <div class="kpi-value">${m.records.toLocaleString()}</div>
      <div class="kpi-sub">Low: ${dist.Low} &middot; Med: ${dist.Medium} &middot; High: ${dist.High}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Active Rules</div>
      <div class="kpi-value">8 Rules</div>
      <div class="kpi-sub">Single + Multi-Reading Combos</div>
    </div>
  `;

  // Populate threshold form
  const tf = document.getElementById("threshold-form");
  Object.entries(summary.thresholds).forEach(([k, v]) => {
    const input = tf.querySelector(`[name="${k}"]`);
    if (input) input.value = v;
  });

  // Feature Importance chart
  renderChart("hss-importance-chart", {
    type: "bar",
    data: {
      labels: summary.feature_importance.map((f) => f.feature),
      datasets: [
        {
          label: "Importance",
          data: summary.feature_importance.map((f) => f.importance),
          backgroundColor: "#8b5cf6",
          borderRadius: 5,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
    },
  });

  // Sample rows table (de-identified)
  const cols = [
    "anon_patient_id",
    "spo2",
    "systolic_bp",
    "diastolic_bp",
    "heart_rate",
    "resp_rate",
    "temperature_c",
    "age",
    "risk_level",
  ];
  const thead = `<thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead>`;
  const tbody = `<tbody>${summary.sample_rows
    .map(
      (r) =>
        `<tr>${cols
          .map((c) =>
            c === "risk_level"
              ? `<td><span class="pill risk-${r[c]}">${r[c]}</span></td>`
              : `<td>${r[c]}</td>`
          )
          .join("")}</tr>`
    )
    .join("")}</tbody>`;
  document.getElementById("hss-table").innerHTML = thead + tbody;

  // PII stripping preview
  if (summary.pii_preview && summary.pii_preview.length > 0) {
    const sample = summary.pii_preview[0];
    document.getElementById("pii-preview-box").innerHTML = `
      <div class="result-box">
        <div class="label">Raw Record (Before De-identification)</div>
        <div><strong>${sample.raw.patient_id}</strong> &middot; ${sample.raw.patient_name} &middot; DOB: ${sample.raw.dob} &middot; Phone: ${sample.raw.phone} &middot; SSN: ${sample.raw.ssn}</div>
      </div>
      <div class="result-box">
        <div class="label">De-identified Record (Used for ML)</div>
        <div><strong>${sample.deidentified.anon_patient_id}</strong> &middot; Stripped: <code>${sample.deidentified.pii_removed_fields.join(", ")}</code></div>
        <div style="margin-top:4px;color:var(--muted);">${sample.deidentified.clinical_note}</div>
      </div>
    `;
  }
}

async function runHSSPredict() {
  const fd = new FormData(document.getElementById("hss-form"));
  const payload = Object.fromEntries(fd.entries());
  Object.keys(payload).forEach((k) => {
    payload[k] = k === "age" ? parseInt(payload[k], 10) : parseFloat(payload[k]);
  });

  const res = await api("/api/hss/predict", {
    method: "POST",
    body: JSON.stringify(payload),
  });

  document.getElementById("hss-result").innerHTML = `
    <div class="risk-banner risk-${res.combined_risk_level}">
      <span>Combined Risk Alert: <strong>${res.combined_risk_level}</strong></span>
      <span>ML: ${res.ml_risk_level} &middot; Threshold: ${res.threshold_risk_level}</span>
    </div>
    <div>
      <div class="kpi-label" style="margin-bottom:6px;">Triggered Threshold Rules</div>
      <ul class="rules-list">
        ${res.triggered_rules.map((r) => `<li>${r}</li>`).join("")}
      </ul>
    </div>
  `;

  renderChart("hss-prob-chart", {
    type: "bar",
    data: {
      labels: ["Low Risk", "Medium Risk", "High Risk"],
      datasets: [
        {
          label: "XGBoost Probability",
          data: [
            res.probabilities.Low,
            res.probabilities.Medium,
            res.probabilities.High,
          ],
          backgroundColor: ["#16a34a", "#d97706", "#dc2626"],
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: { y: { min: 0, max: 1 } },
      plugins: { legend: { display: false } },
    },
  });
}

const HSS_PRESETS = {
  stable: { spo2: 98.0, systolic_bp: 118, diastolic_bp: 76, heart_rate: 72, resp_rate: 16, temperature_c: 36.7, age: 42 },
  moderate: { spo2: 93.2, systolic_bp: 146, diastolic_bp: 90, heart_rate: 102, resp_rate: 22, temperature_c: 37.9, age: 61 },
  critical: { spo2: 88.5, systolic_bp: 168, diastolic_bp: 105, heart_rate: 124, resp_rate: 28, temperature_c: 39.1, age: 74 },
};

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const preset = HSS_PRESETS[btn.dataset.preset];
    const form = document.getElementById("hss-form");
    Object.entries(preset).forEach(([k, v]) => {
      const input = form.querySelector(`[name="${k}"]`);
      if (input) input.value = v;
    });
    await runHSSPredict();
  });
});

document.getElementById("hss-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    await runHSSPredict();
  } catch (err) {
    showToast(`HSS Error: ${err.message}`);
  }
});

document.getElementById("threshold-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  const thresholds = {};
  for (const [k, v] of fd.entries()) {
    thresholds[k] = parseFloat(v);
  }
  try {
    const res = await api("/api/hss/thresholds", {
      method: "POST",
      body: JSON.stringify({ thresholds, retrain: true }),
    });
    renderHSSSummary(res.summary);
    await runHSSPredict();
    showToast(`Thresholds updated & XGBoost retrained (Acc = ${(res.metrics.accuracy * 100).toFixed(1)}%)`);
  } catch (err) {
    showToast(`Threshold update failed: ${err.message}`);
  }
});

document.getElementById("hss-retrain-btn").addEventListener("click", async () => {
  const num_records = parseInt(document.getElementById("hss-retrain-records").value, 10);
  const seed = parseInt(document.getElementById("hss-retrain-seed").value, 10);
  try {
    const res = await api("/api/hss/retrain", {
      method: "POST",
      body: JSON.stringify({ num_records, seed }),
    });
    renderHSSSummary(res.summary);
    await runHSSPredict();
    showToast(`HSS model retrained (Acc = ${(res.metrics.accuracy * 100).toFixed(1)}%)`);
  } catch (err) {
    showToast(`Retrain failed: ${err.message}`);
  }
});

async function runPIIRedact() {
  const text = document.getElementById("pii-input").value;
  const use_gemini = document.getElementById("pii-use-gemini").checked;
  const gemini_api_key = document.getElementById("pii-gemini-key").value.trim() || null;
  const res = await api("/api/hss/redact", {
    method: "POST",
    body: JSON.stringify({ text, use_gemini, gemini_api_key }),
  });
  document.getElementById("pii-output").innerHTML = `
    <div class="label">Redacted Output (${res.method})</div>
    <div style="margin-top:4px;">${res.redacted_text}</div>
  `;
}

document.getElementById("pii-redact-btn").addEventListener("click", async () => {
  try {
    await runPIIRedact();
  } catch (err) {
    showToast(`PII Redaction failed: ${err.message}`);
  }
});

// ==================== INIT ====================
async function init() {
  try {
    const [essSum, hssSum] = await Promise.all([
      api("/api/ess/summary"),
      api("/api/hss/summary"),
    ]);
    renderESSSummary(essSum);
    renderHSSSummary(hssSum);
    await Promise.all([runESSPredict(), runHSSPredict(), runPIIRedact()]);
  } catch (err) {
    showToast(`Initialization failed: ${err.message}`);
  }
}

init();

