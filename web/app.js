const API_BASE_URL = "";

const CLINICAL_IDS = ["age", "sex", "education", "mmse", "adas13", "cdrsb", "faq", "apoe4"];
const MRI_IDS = ["fs_vol_01", "fs_vol_02", "hippocampal_atrophy_rate"];
const PET_IDS = ["centiloid", "tracer_code"];

function readNumberGroup(ids) {
  const out = {};
  let hasAny = false;
  for (const id of ids) {
    const raw = document.getElementById(id)?.value?.trim();
    if (raw !== undefined && raw !== "") {
      out[id] = Number(raw);
      hasAny = true;
    }
  }
  return hasAny ? out : null;
}

function renderRiskChart(horizons, risks) {
  const svg = document.getElementById("riskChart");
  const w = 420;
  const h = 180;
  const pad = 28;
  const maxRisk = Math.max(0.5, ...risks);

  const pts = risks.map((r, i) => {
    const x = pad + (i / (risks.length - 1)) * (w - 2 * pad);
    const y = h - pad - (r / maxRisk) * (h - 2 * pad);
    return { x, y, r, m: horizons[i] };
  });

  const poly = pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
  const circles = pts
    .map(
      (p) =>
        `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="4" fill="#38bdf8" />` +
        `<text x="${p.x.toFixed(1)}" y="${h - 8}" fill="#94a3b8" font-size="10" text-anchor="middle">${p.m}m</text>` +
        `<text x="${p.x.toFixed(1)}" y="${(p.y - 8).toFixed(1)}" fill="#f8fafc" font-size="10" text-anchor="middle">${(p.r * 100).toFixed(1)}%</text>`
    )
    .join("");

  svg.innerHTML = `
    <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="#334155" />
    <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="${poly}" />
    ${circles}
  `;
}

document.getElementById("loadSampleBtn").addEventListener("click", async () => {
  const res = await fetch(`${API_BASE_URL}/sample`);
  const sample = await res.json();
  for (const id of CLINICAL_IDS) {
    document.getElementById(id).value = sample.clinical?.[id] ?? "";
  }
  for (const id of MRI_IDS) {
    document.getElementById(id).value = sample.mri?.[id] ?? "";
  }
  for (const id of PET_IDS) {
    document.getElementById(id).value = "";
  }
});

document.getElementById("predictBtn").addEventListener("click", async () => {
  const payload = {
    clinical: readNumberGroup(CLINICAL_IDS),
    mri: readNumberGroup(MRI_IDS),
    pet: readNumberGroup(PET_IDS),
    threshold: Number(document.getElementById("threshold").value || 0.25),
  };

  const res = await fetch(`${API_BASE_URL}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    alert(data.detail || "Prediction error");
    return;
  }

  document.getElementById("patternBadge").textContent = `Pattern: ${data.availability_pattern}`;
  document.getElementById("risk24Text").textContent = `${(data.risk_24m * 100).toFixed(1)}%`;
  renderRiskChart(data.horizons_months, data.cumulative_conversion_risk);

  const w = data.expert_precision_share_24m;
  document.getElementById("weightsText").textContent =
    `Clinical: ${(w.clinical * 100).toFixed(1)}% | MRI: ${(w.mri * 100).toFixed(1)}% | PET: ${(w.pet * 100).toFixed(1)}%`;

  if (data.pet_triage) {
    document.getElementById("petRecText").textContent = data.pet_triage.recommendation;
    document.getElementById("petMetricsText").textContent =
      `Decision-Flip Probability: ${(data.pet_triage.p_decision_flip * 100).toFixed(1)}% | ` +
      `Expected Net Benefit Gain: ${data.pet_triage.expected_net_benefit_gain.toFixed(4)} | ` +
      `Expected Post-PET 24m Risk: ${(data.pet_triage.expected_post_pet_risk_24m * 100).toFixed(1)}% (±${(data.pet_triage.post_pet_risk_std * 100).toFixed(1)}%)`;
  } else {
    document.getElementById("petRecText").textContent = "PET Provided in Input";
    document.getElementById("petMetricsText").textContent =
      "Amyloid PET was included directly in this prediction; triage simulation is skipped.";
  }
});
