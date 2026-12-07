/* ==========================================================================
   geometric-dnn — Data-Driven Interactive SVG Charts
   ========================================================================== */

(function (global) {
  "use strict";

  const Charts = {};

  const GRADE_NAMES = [
    "Scalar (1)",
    "Vectors (eᵢ)",
    "Bivectors (planes)",
    "Trivectors (3-vol)",
    "4-Vectors (mid)",
    "5-Vectors",
    "6-Vectors",
    "7-Vectors",
    "Pseudoscalar (I)",
  ];
  const BINOM8 = [1, 8, 28, 56, 70, 56, 28, 8, 1];

  function esc(str) {
    return String(str).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function colorOf(arm, armsMeta) {
    return (armsMeta && armsMeta[arm] && armsMeta[arm].color) || "#94a3b8";
  }

  /* ------------------------------------------------------------------------
     1. Cl(8,0) GRADE PYRAMID (Binomial Prior vs Trained gsquare Energy)
     ------------------------------------------------------------------------ */
  Charts.renderGradePyramid = function (svg, data) {
    if (!svg) return;
    const W = 540, H = 250;
    const pad = { l: 44, r: 18, t: 28, b: 42 };
    const iw = W - pad.l - pad.r;
    const ih = H - pad.t - pad.b;

    const modGrades = data?.exp1?.modadd?.diagnostics?.gsquareDiagnostics?.trainedGrades;
    const s5Grades = data?.exp1?.s5?.diagnostics?.gsquareDiagnostics?.trainedGrades;
    const prior = BINOM8.map((c) => c / 256);

    const maxVal = 0.30;
    const barGroupW = iw / 9;
    const yOf = (v) => pad.t + ih - (v / maxVal) * ih;

    let html = "";
    // Gridlines
    [0, 0.1, 0.2, 0.3].forEach((v) => {
      const y = yOf(v);
      html += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="rgba(148,163,184,0.12)" stroke-dasharray="3,4"/>`;
      html += `<text x="${pad.l - 7}" y="${y + 3.5}" text-anchor="end" fill="#7c8ea8" font-family="JetBrains Mono,monospace" font-size="9.5">${Math.round(v * 100)}%</text>`;
    });

    for (let k = 0; k <= 8; k++) {
      const cx = pad.l + (k + 0.5) * barGroupW;
      const bw = Math.min(28, barGroupW * 0.6);
      const yPrior = yOf(prior[k]);
      const hPrior = pad.t + ih - yPrior;

      const trMod = modGrades ? modGrades[k] : prior[k];
      const trS5 = s5Grades ? s5Grades[k] : prior[k];

      const tipBody =
        `<strong>${GRADE_NAMES[k]}</strong><br>` +
        `Basis blades: <strong>C(8,${k}) = ${BINOM8[k]}</strong> (${(prior[k] * 100).toFixed(1)}%)` +
        (modGrades ? `<br>Trained (modadd): <strong>${(trMod * 100).toFixed(1)}%</strong>` : "") +
        (s5Grades ? `<br>Trained (S₅): <strong>${(trS5 * 100).toFixed(1)}%</strong>` : "");

      // Theoretical binomial bar
      html += `<rect x="${(cx - bw / 2).toFixed(1)}" y="${yPrior.toFixed(1)}" width="${bw.toFixed(1)}" height="${hPrior.toFixed(1)}" rx="4"
        fill="rgba(34,211,238,0.22)" stroke="rgba(34,211,238,0.65)" stroke-width="1.2"
        data-tip-title="Grade ${k} · Cl(8,0)" data-tip-body="${esc(tipBody)}"/>`;

      // Trained S5 marker dot
      if (s5Grades) {
        const ys = yOf(trS5);
        html += `<circle cx="${(cx + 4).toFixed(1)}" cy="${ys.toFixed(1)}" r="3.6" fill="#f59e0b" stroke="#060911" stroke-width="1.2"
          data-tip-title="Grade ${k} · Trained S₅" data-tip-body="${esc(tipBody)}"/>`;
      }
      // Trained modadd marker dot
      if (modGrades) {
        const ym = yOf(trMod);
        html += `<circle cx="${(cx - 4).toFixed(1)}" cy="${ym.toFixed(1)}" r="3.6" fill="#22d3ee" stroke="#060911" stroke-width="1.2"
          data-tip-title="Grade ${k} · Trained modadd" data-tip-body="${esc(tipBody)}"/>`;
      }

      // Count above bar
      html += `<text x="${cx.toFixed(1)}" y="${(yPrior - 6).toFixed(1)}" text-anchor="middle" fill="#b4c2d9" font-family="JetBrains Mono,monospace" font-size="9">${BINOM8[k]}</text>`;
      // Grade label below
      html += `<text x="${cx.toFixed(1)}" y="${H - pad.b + 16}" text-anchor="middle" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="10">g=${k}</text>`;
    }

    // Legend top right
    html += `<g transform="translate(${W - 228}, 10)" font-family="JetBrains Mono,monospace" font-size="9.5" fill="#94a3b8">
      <rect x="0" y="-7" width="10" height="8" rx="2" fill="rgba(34,211,238,0.25)" stroke="#22d3ee"/>
      <text x="14" y="0">C(8,k)/256</text>
      <circle cx="96" cy="-3" r="3.5" fill="#22d3ee"/>
      <text x="104" y="0">modadd</text>
      <circle cx="162" cy="-3" r="3.5" fill="#f59e0b"/>
      <text x="170" y="0">S₅</text>
    </g>`;

    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = html;
  };

  /* ------------------------------------------------------------------------
     2. REUSABLE INTERACTIVE GROKKING CURVE EXPLORER
     ------------------------------------------------------------------------ */
  Charts.renderGrokkingChart = function (svg, armEntries, armsMeta, opts = {}) {
    if (!svg) return;
    const {
      metric = "test",
      showSeeds = true,
      hiddenArms = new Set(),
      cutoffStep = null,
      maxStepOverride = null,
    } = opts;

    const W = 740, H = 315;
    const pad = { l: 54, r: 22, t: 22, b: 38 };
    const iw = W - pad.l - pad.r;
    const ih = H - pad.t - pad.b;

    const visibleEntries = Object.entries(armEntries).filter(
      ([arm, entry]) => !hiddenArms.has(arm) && entry && ((entry.medianCurve && entry.medianCurve.length) || (entry.seedCurves && entry.seedCurves.length))
    );

    if (!visibleEntries.length) {
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="#7c8ea8" font-family="JetBrains Mono,monospace" font-size="12">No curve data available for selected arms.</text>`;
      return;
    }

    // Determine x-axis max step cleanly (cap runaway non-converging 20000-step tails smoothly if needed)
    let rawMaxStep = 500;
    visibleEntries.forEach(([, e]) => {
      (e.medianCurve || []).forEach((pt) => { if (pt[0] > rawMaxStep) rawMaxStep = pt[0]; });
    });
    const maxStep = maxStepOverride || rawMaxStep;

    const isLoss = metric === "loss";
    const colIdx = { loss: 1, train: 2, val: 3, test: 4, gap: 4 }[metric] ?? 4;

    const xOf = (step) => pad.l + (Math.min(step, maxStep) / Math.max(1, maxStep)) * iw;

    let minLogLoss = -5, maxLogLoss = 1;
    if (isLoss) {
      let lo = 1e-5, hi = 5;
      visibleEntries.forEach(([, e]) => {
        (e.medianCurve || []).forEach((pt) => {
          if (pt[1] > 0) {
            if (pt[1] < lo) lo = pt[1];
            if (pt[1] > hi) hi = pt[1];
          }
        });
      });
      minLogLoss = Math.floor(Math.log10(Math.max(1e-6, lo)));
      maxLogLoss = Math.ceil(Math.log10(Math.max(1, hi)));
    }

    const yOf = (val) => {
      if (isLoss) {
        const lv = Math.log10(Math.max(1e-6, val));
        const clamped = Math.min(maxLogLoss, Math.max(minLogLoss, lv));
        return pad.t + ih - ((clamped - minLogLoss) / Math.max(1, maxLogLoss - minLogLoss)) * ih;
      }
      return pad.t + ih - Math.max(0, Math.min(1, val)) * ih;
    };

    let html = "";

    // Y gridlines
    if (isLoss) {
      for (let p = minLogLoss; p <= maxLogLoss; p++) {
        const y = yOf(Math.pow(10, p));
        html += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="rgba(148,163,184,0.12)" stroke-dasharray="3,4"/>`;
        html += `<text x="${pad.l - 8}" y="${y + 3.5}" text-anchor="end" fill="#7c8ea8" font-family="JetBrains Mono,monospace" font-size="9.5">10^${p}</text>`;
      }
    } else {
      [0, 0.25, 0.5, 0.75, 0.99, 1.0].forEach((v) => {
        const y = yOf(v);
        const isTarget = v === 0.99;
        html += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}"
          stroke="${isTarget ? "rgba(52,211,153,0.45)" : "rgba(148,163,184,0.12)"}"
          stroke-dasharray="${isTarget ? "5,4" : "3,4"}"/>`;
        if (!isTarget) {
          html += `<text x="${pad.l - 8}" y="${y + 3.5}" text-anchor="end" fill="#7c8ea8" font-family="JetBrains Mono,monospace" font-size="9.5">${Math.round(v * 100)}%</text>`;
        } else {
          html += `<text x="${W - pad.r - 4}" y="${y - 5}" text-anchor="end" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="9">99% target</text>`;
        }
      });
    }

    // X ticks
    const tickCount = 6;
    for (let i = 0; i <= tickCount; i++) {
      const s = Math.round((maxStep * i) / tickCount);
      const x = xOf(s);
      html += `<line x1="${x}" y1="${pad.t}" x2="${x}" y2="${H - pad.b}" stroke="rgba(148,163,184,0.07)"/>`;
      html += `<text x="${x}" y="${H - pad.b + 16}" text-anchor="middle" fill="#7c8ea8" font-family="JetBrains Mono,monospace" font-size="9.5">${s.toLocaleString()}</text>`;
    }
    html += `<text x="${pad.l + iw / 2}" y="${H - 5}" text-anchor="middle" fill="#64748b" font-family="JetBrains Mono,monospace" font-size="9.5">Optimization Step (AdamW)</text>`;

    function pathFromCurve(curve, cIdx) {
      const pts = [];
      for (const pt of curve) {
        if (pt[0] > maxStep) break;
        if (cutoffStep !== null && pt[0] > cutoffStep) break;
        pts.push([xOf(pt[0]), yOf(pt[cIdx])]);
      }
      if (!pts.length) return "";
      return pts.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
    }

    // 1. Individual seed traces (translucent)
    if (showSeeds) {
      visibleEntries.forEach(([arm, entry]) => {
        const col = colorOf(arm, armsMeta);
        (entry.seedCurves || []).forEach((sc) => {
          const d = pathFromCurve(sc.curve, colIdx);
          if (d) {
            html += `<path d="${d}" fill="none" stroke="${col}" stroke-opacity="0.20" stroke-width="1.2"/>`;
          }
        });
      });
    }

    // 2. If "gap" mode, draw dashed median TRAIN curve behind TEST curve
    if (metric === "gap") {
      visibleEntries.forEach(([arm, entry]) => {
        const col = colorOf(arm, armsMeta);
        const dTrain = pathFromCurve(entry.medianCurve || [], 2);
        if (dTrain) {
          html += `<path d="${dTrain}" fill="none" stroke="${col}" stroke-opacity="0.48" stroke-width="1.6" stroke-dasharray="4,3"/>`;
        }
      });
    }

    // 3. Bold median curves + endpoint markers
    visibleEntries.forEach(([arm, entry]) => {
      const col = colorOf(arm, armsMeta);
      const curve = entry.medianCurve || [];
      const d = pathFromCurve(curve, colIdx);
      if (d) {
        html += `<path d="${d}" fill="none" stroke="${col}" stroke-width="2.7" stroke-linecap="round" stroke-linejoin="round"/>`;
      }
      // Endpoint dot at current visible last point
      const shown = curve.filter((pt) => pt[0] <= maxStep && (cutoffStep === null || pt[0] <= cutoffStep));
      if (shown.length) {
        const last = shown[shown.length - 1];
        const lx = xOf(last[0]), ly = yOf(last[colIdx]);
        html += `<circle cx="${lx.toFixed(1)}" cy="${ly.toFixed(1)}" r="4.2" fill="${col}" stroke="#060911" stroke-width="1.5"/>`;
      }
      // Mark heldMedianStep with subtle ring if visible
      if (!isLoss && entry.heldMedianStep && entry.heldMedianStep <= maxStep && (cutoffStep === null || entry.heldMedianStep <= cutoffStep)) {
        const hx = xOf(entry.heldMedianStep);
        const hy = yOf(0.99);
        html += `<circle cx="${hx.toFixed(1)}" cy="${hy.toFixed(1)}" r="5.5" fill="none" stroke="${col}" stroke-width="1.6" stroke-dasharray="2,2"/>`;
      }
    });

    // Scrubber cursor line
    if (cutoffStep !== null && cutoffStep < maxStep) {
      const cx = xOf(cutoffStep);
      html += `<line x1="${cx.toFixed(1)}" y1="${pad.t}" x2="${cx.toFixed(1)}" y2="${H - pad.b}" stroke="rgba(34,211,238,0.55)" stroke-width="1.2" stroke-dasharray="4,3"/>`;
    }

    // Hover crosshair layer
    html += `<line class="crosshair-line" x1="0" y1="${pad.t}" x2="0" y2="${H - pad.b}" stroke="rgba(226,232,240,0.35)" stroke-width="1" opacity="0"/>`;
    html += `<rect class="hover-capture" x="${pad.l}" y="${pad.t}" width="${iw}" height="${ih}" fill="transparent" style="cursor:crosshair"/>`;

    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = html;

    // Attach dynamic hover readout
    const capture = svg.querySelector(".hover-capture");
    const crosshair = svg.querySelector(".crosshair-line");
    if (capture && crosshair && global.GDNN_TOOLTIP) {
      capture.addEventListener("mousemove", (e) => {
        const rect = svg.getBoundingClientRect();
        const sx = ((e.clientX - rect.left) / rect.width) * W;
        const stepApprox = Math.max(0, Math.round(((sx - pad.l) / iw) * maxStep / 50) * 50);
        const clampedX = Math.max(pad.l, Math.min(W - pad.r, sx));
        crosshair.setAttribute("x1", clampedX);
        crosshair.setAttribute("x2", clampedX);
        crosshair.setAttribute("opacity", "1");

        const rows = visibleEntries.map(([arm, entry]) => {
          const curve = entry.medianCurve || [];
          if (!curve.length) return "";
          // Find nearest point <= stepApprox (or last point if early stopped)
          let best = curve[0];
          for (const pt of curve) {
            if (pt[0] <= stepApprox) best = pt;
            else break;
          }
          const col = colorOf(arm, armsMeta);
          const valStr = isLoss
            ? best[1].toExponential(2)
            : metric === "gap"
              ? `train ${(best[2] * 100).toFixed(1)}% · test <strong>${(best[4] * 100).toFixed(1)}%</strong>`
              : `<strong>${(best[colIdx] * 100).toFixed(1)}%</strong>`;
          return `<div style="display:flex;justify-content:space-between;gap:12px;align-items:center;">
            <span style="color:${col};font-family:JetBrains Mono,monospace;">● ${esc(arm)}</span>
            <span style="font-family:JetBrains Mono,monospace;">${valStr}</span>
          </div>`;
        });
        global.GDNN_TOOLTIP.show(e, `Step ~${stepApprox.toLocaleString()} (median)`, rows.join(""));
      });
      capture.addEventListener("mouseleave", () => {
        crosshair.setAttribute("opacity", "0");
        global.GDNN_TOOLTIP.hide();
      });
    }
  };

  /* ------------------------------------------------------------------------
     3. EXPERIMENT 1: FOURIER SPARSITY CHART (modadd)
     ------------------------------------------------------------------------ */
  Charts.renderFourierChart = function (svg, freqData, armsMeta) {
    if (!svg || !freqData || !freqData.rows) return;
    const W = 580, H = 246;
    const pad = { l: 136, r: 126, t: 30, b: 18 };
    const iw = W - pad.l - pad.r;
    const rows = freqData.rows;
    const rowH = (H - pad.t - pad.b) / Math.max(1, rows.length);

    let html = `<text x="${pad.l}" y="16" fill="#7c8ea8" font-family="JetBrains Mono,monospace" font-size="9.5">Effective frequencies (of 56) — lower = sparser spectrum</text>`;

    rows.forEach((r, idx) => {
      const y = pad.t + idx * rowH + 6;
      const bh = Math.max(14, rowH - 14);
      const col = r.arm.includes("untrained") ? "#64748b" : colorOf(r.arm, armsMeta);
      const frac = Math.min(1, (r.effectiveFreqs || 0) / 56);
      const bw = Math.max(4, frac * iw);
      const top5Pct = Math.round((r.top5Energy || 0) * 100);
      const lbl = r.arm === "untrained reference" ? "untrained ref" : r.arm;

      html += `<text x="${pad.l - 10}" y="${y + bh * 0.72}" text-anchor="end" fill="${r.arm.includes("untrained") ? "#7c8ea8" : "#e2e8f0"}" font-family="JetBrains Mono,monospace" font-size="10.5">${esc(lbl)}</text>`;
      html += `<rect x="${pad.l}" y="${y}" width="${iw}" height="${bh}" rx="4" fill="rgba(148,163,184,0.08)"/>`;
      html += `<rect x="${pad.l}" y="${y}" width="${bw.toFixed(1)}" height="${bh}" rx="4" fill="${col}" fill-opacity="0.82"
        data-tip-title="${esc(r.arm)} · Fourier Sparsity"
        data-tip-body="Effective frequencies: <strong>${r.effectiveFreqs}</strong> / 56<br>Energy in top-5 frequencies: <strong>${top5Pct}%</strong>"/>`;
      html += `<text x="${pad.l + bw + 8}" y="${y + bh * 0.72}" fill="${col}" font-family="JetBrains Mono,monospace" font-size="10" font-weight="600">${r.effectiveFreqs.toFixed(1)} (${top5Pct}% top-5)</text>`;
    });

    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = html;
  };

  /* ------------------------------------------------------------------------
     4. EXPERIMENT 1: S5 IRREDUCIBLE REPRESENTATION ENERGY CHART
     ------------------------------------------------------------------------ */
  Charts.renderIrrepChart = function (svg, irrepData, armsMeta) {
    if (!svg || !irrepData || !irrepData.rows) return;
    const W = 540, H = 250;
    const pad = { l: 44, r: 16, t: 28, b: 56 };
    const iw = W - pad.l - pad.r;
    const ih = H - pad.t - pad.b;

    const names = irrepData.names;
    const shortNames = names.map((n) =>
      n.replace("standard (dim 4)", "std (4)")
        .replace("standard x sign (4)", "std×sgn (4)")
        .replace("dim 5 x sign", "5×sgn")
    );
    const rows = irrepData.rows;
    const nGroups = names.length;
    const nBars = rows.length;
    const maxV = 0.60;
    const groupW = iw / nGroups;
    const bw = Math.min(13, (groupW - 10) / nBars);
    const yOf = (v) => pad.t + ih - (v / maxV) * ih;

    let html = "";
    [0, 0.2, 0.4, 0.6].forEach((v) => {
      const y = yOf(v);
      html += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="rgba(148,163,184,0.12)" stroke-dasharray="3,4"/>`;
      html += `<text x="${pad.l - 7}" y="${y + 3.5}" text-anchor="end" fill="#7c8ea8" font-family="JetBrains Mono,monospace" font-size="9.5">${Math.round(v * 100)}%</text>`;
    });

    for (let g = 0; g < nGroups; g++) {
      const gx = pad.l + g * groupW + (groupW - nBars * (bw + 2)) * 0.5;
      rows.forEach((r, ri) => {
        const val = r.values[g] || 0;
        const y = yOf(val);
        const h = Math.max(1, pad.t + ih - y);
        const col = r.arm.includes("untrained") ? "#475569" : colorOf(r.arm, armsMeta);
        const x = gx + ri * (bw + 2);
        html += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${h.toFixed(1)}" rx="2.5"
          fill="${col}" fill-opacity="${r.arm.includes("untrained") ? "0.6" : "0.9"}"
          data-tip-title="${esc(names[g])}"
          data-tip-body="${esc(r.arm)}: <strong>${Math.round(val * 100)}%</strong> of embedding energy"/>`;
      });
      const cx = pad.l + (g + 0.5) * groupW;
      html += `<text x="${cx.toFixed(1)}" y="${H - pad.b + 15}" text-anchor="middle" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="8.8">${esc(shortNames[g])}</text>`;
    }

    // Compact legend at top
    let lx = pad.l;
    rows.forEach((r) => {
      const col = r.arm.includes("untrained") ? "#64748b" : colorOf(r.arm, armsMeta);
      const lbl = r.arm.replace("untrained reference", "untrained");
      html += `<rect x="${lx}" y="8" width="9" height="9" rx="2" fill="${col}"/>`;
      html += `<text x="${lx + 13}" y="16" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="9.5">${esc(lbl)}</text>`;
      lx += lbl.length * 6.5 + 26;
    });

    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = html;
  };

  /* ------------------------------------------------------------------------
     5. EXPERIMENT 1: LINEAR CKA SIMILARITY HEATMAP
     ------------------------------------------------------------------------ */
  Charts.renderCKAHeatmap = function (container, ckaData, armsMeta) {
    if (!container || !ckaData) return;
    const { arms, matrix } = ckaData;
    let html = `<table><thead><tr><th>Linear CKA</th>${arms.map((a) => `<th class="num" style="color:${colorOf(a, armsMeta)}">${esc(a)}</th>`).join("")}</tr></thead><tbody>`;
    arms.forEach((rowArm, i) => {
      html += `<tr><td style="font-family:JetBrains Mono,monospace;font-weight:600;color:${colorOf(rowArm, armsMeta)}">${esc(rowArm)}</td>`;
      arms.forEach((colArm, j) => {
        const val = matrix[i]?.[j];
        const v = val == null ? 0 : val;
        const alpha = Math.min(0.85, Math.max(0.06, v * 1.65));
        const isDiag = i === j;
        const bg = isDiag ? `rgba(34,211,238,${alpha.toFixed(2)})` : `rgba(167,139,250,${(alpha * 0.78).toFixed(2)})`;
        const tip = isDiag
          ? `Same arm across different fresh seeds: CKA = <strong>${v.toFixed(2)}</strong>`
          : `Cross-arm representation similarity (${rowArm} vs ${colArm}): CKA = <strong>${v.toFixed(2)}</strong>`;
        html += `<td class="num" style="background:${bg};color:${v > 0.28 ? "#060911" : "#eef3fb"};font-weight:${isDiag ? "700" : "500"};cursor:default;"
          data-tip-title="CKA(${esc(rowArm)}, ${esc(colArm)})" data-tip-body="${esc(tip)}">${val == null ? "—" : val.toFixed(2)}</td>`;
      });
      html += `</tr>`;
    });
    html += `</tbody></table>`;
    container.innerHTML = html;
  };

  /* ------------------------------------------------------------------------
     6. EXPERIMENT 1: gsquare INTERNAL MECHANICS BARS
     ------------------------------------------------------------------------ */
  Charts.renderGSquareMechanics = function (container, diag) {
    if (!container || !diag || !diag.metrics) {
      if (container) container.innerHTML = `<p class="card-subtitle">No geometric-square internal diagnostics available for this run yet.</p>`;
      return;
    }
    const html = diag.metrics.map((m) => {
      const isRank = m.label.toLowerCase().includes("rank");
      const maxVal = isRank ? 16 : 1;
      const pctTr = Math.min(100, ((m.trained || 0) / maxVal) * 100);
      const pctUn = Math.min(100, ((m.untrained || 0) / maxVal) * 100);
      const fmt = (v) => isRank ? `${v.toFixed(1)} / 16` : `${Math.round(v * 100)}%`;
      const delta = m.trained - m.untrained;
      const badge = isRank
        ? `↓ ${Math.abs(delta).toFixed(1)} rank compression (low-rank irrep subspace)`
        : `↑ +${Math.round(delta * 100)}pp cross-product amplification (XₐX_b + X_bXₐ)`;
      return `
        <div style="margin-bottom:1rem;">
          <div style="display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:6px;">
            <span style="font-size:0.84rem;color:#eef3fb;font-weight:500;">${esc(m.label)}</span>
            <span style="font-family:JetBrains Mono,monospace;font-size:0.75rem;color:#22d3ee;">${badge}</span>
          </div>
          <div style="display:grid;grid-template-columns:76px 1fr 64px;align-items:center;gap:8px;margin-bottom:4px;">
            <span style="font-family:JetBrains Mono,monospace;font-size:0.74rem;color:#7c8ea8;">Untrained</span>
            <div style="height:10px;background:rgba(148,163,184,0.12);border-radius:5px;overflow:hidden;">
              <div style="width:${pctUn.toFixed(1)}%;height:100%;background:#64748b;border-radius:5px;"></div>
            </div>
            <span style="font-family:JetBrains Mono,monospace;font-size:0.76rem;color:#94a3b8;text-align:right;">${fmt(m.untrained)}</span>
          </div>
          <div style="display:grid;grid-template-columns:76px 1fr 64px;align-items:center;gap:8px;">
            <span style="font-family:JetBrains Mono,monospace;font-size:0.74rem;color:#22d3ee;font-weight:600;">Trained</span>
            <div style="height:12px;background:rgba(148,163,184,0.12);border-radius:6px;overflow:hidden;">
              <div style="width:${pctTr.toFixed(1)}%;height:100%;background:linear-gradient(90deg,#22d3ee,#38bdf8);border-radius:6px;"></div>
            </div>
            <span style="font-family:JetBrains Mono,monospace;font-size:0.78rem;color:#22d3ee;font-weight:700;text-align:right;">${fmt(m.trained)}</span>
          </div>
        </div>
      `;
    }).join("");
    container.innerHTML = html;
  };

  /* ------------------------------------------------------------------------
     7. EXPERIMENT 1B HERO: SAMPLE EFFICIENCY FRONTIER ACROSS ALL 8 GROUPS
     ------------------------------------------------------------------------ */
  Charts.renderFrontierChart = function (svg, data, opts = {}) {
    if (!svg || !data) return;
    const {
      mode = "majority", // "majority" or "unanimous"
      selectedTask = null,
      hiddenArms = new Set(),
      onSelectTask = null,
    } = opts;

    const tasks = data.taskOrder || [];
    const arms = (data.armOrder || []).filter((a) => !hiddenArms.has(a));
    if (!tasks.length) return;

    const W = 940, H = 370;
    const pad = { l: 64, r: 28, t: 54, b: 64 };
    const iw = W - pad.l - pad.r;
    const ih = H - pad.t - pad.b;

    // Top 44px of plot area is the explicit "FAILED (> max tried)" zone
    const failBandH = 44;
    const mainTop = pad.t + failBandH + 14;
    const mainH = ih - failBandH - 14;

    // Y range for generalizing fractions: 0.11 (bottom, best) to 0.53 (top, worst)
    const minF = 0.11, maxF = 0.53;
    const yOf = (f) => mainTop + mainH - ((f - minF) / (maxF - minF)) * mainH;
    const xOf = (idx) => pad.l + (tasks.length === 1 ? iw / 2 : (idx / (tasks.length - 1)) * iw);

    let html = "";

    // Shaded Algebraic Regimes: Abelian/Low-dim (d_max <= 2) vs High-dim Non-Abelian (d_max >= 3)
    const splitIdx = tasks.findIndex((t) => (data.tasksMeta[t]?.maxIrrep || 0) >= 3);
    if (splitIdx > 0) {
      const splitX = (xOf(splitIdx - 1) + xOf(splitIdx)) * 0.5;
      html += `<rect x="${pad.l - 12}" y="${mainTop}" width="${(splitX - (pad.l - 12)).toFixed(1)}" height="${mainH}" fill="rgba(167,139,250,0.045)" rx="6"/>`;
      html += `<rect x="${splitX.toFixed(1)}" y="${mainTop}" width="${(W - pad.r + 12 - splitX).toFixed(1)}" height="${mainH}" fill="rgba(34,211,238,0.05)" rx="6"/>`;
      html += `<line x1="${splitX.toFixed(1)}" y1="${pad.t}" x2="${splitX.toFixed(1)}" y2="${H - pad.b}" stroke="rgba(34,211,238,0.32)" stroke-dasharray="5,4"/>`;
      html += `<text x="${(pad.l + splitX) * 0.5}" y="${pad.t - 10}" text-anchor="middle" fill="#a78bfa" font-family="JetBrains Mono,monospace" font-size="10">1D–2D Irreps (Abelian / Dihedral)</text>`;
      html += `<text x="${(splitX + W - pad.r) * 0.5}" y="${pad.t - 10}" text-anchor="middle" fill="#22d3ee" font-family="JetBrains Mono,monospace" font-size="10" font-weight="600">Non-Abelian Matrix Irreps (d_max ≥ 3) → Clifford Advantage Regime</text>`;
    }

    // Failure zone band at top
    html += `<rect x="${pad.l - 12}" y="${pad.t}" width="${iw + 24}" height="${failBandH}" rx="8" fill="rgba(251,113,133,0.08)" stroke="rgba(251,113,133,0.28)" stroke-dasharray="4,3"/>`;
    html += `<text x="${pad.l}" y="${pad.t + 16}" fill="#fb7185" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="600">DID NOT GENERALIZE AT LARGEST FRACTION TRIED (✕ = FAILED)</text>`;

    // Horizontal fraction gridlines
    [0.125, 0.175, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5].forEach((f) => {
      const y = yOf(f);
      const lbl = f === 0.125 ? "12.5%" : f === 0.175 ? "17.5%" : `${Math.round(f * 100)}%`;
      html += `<line x1="${pad.l}" y1="${y.toFixed(1)}" x2="${W - pad.r}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.12)" stroke-dasharray="3,4"/>`;
      html += `<text x="${pad.l - 10}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="#7c8ea8" font-family="JetBrains Mono,monospace" font-size="9.5">${lbl}</text>`;
    });

    // Vertical group columns & labels
    tasks.forEach((t, idx) => {
      const x = xOf(idx);
      const tm = data.tasksMeta[t] || { label: t, maxIrrep: "?" };
      const isSel = t === selectedTask;
      if (isSel) {
        html += `<rect x="${(x - 36).toFixed(1)}" y="${pad.t}" width="72" height="${ih}" rx="8" fill="rgba(34,211,238,0.08)" stroke="rgba(34,211,238,0.35)"/>`;
      }
      html += `<line x1="${x.toFixed(1)}" y1="${mainTop}" x2="${x.toFixed(1)}" y2="${H - pad.b}" stroke="rgba(148,163,184,0.08)"/>`;
      html += `<g class="frontier-task-col" data-task="${esc(t)}" style="cursor:pointer;">
        <text x="${x.toFixed(1)}" y="${H - pad.b + 20}" text-anchor="middle" fill="${isSel ? "#22d3ee" : "#eef3fb"}" font-family="Inter,sans-serif" font-size="12" font-weight="${isSel ? "700" : "600"}">${esc(tm.label)}</text>
        <text x="${x.toFixed(1)}" y="${H - pad.b + 36}" text-anchor="middle" fill="${isSel ? "#22d3ee" : "#7c8ea8"}" font-family="JetBrains Mono,monospace" font-size="9.5">${tm.maxIrrep ? `d=${tm.maxIrrep}×${tm.maxIrrep}` : t}</text>
        <text x="${x.toFixed(1)}" y="${H - pad.b + 50}" text-anchor="middle" fill="#52627a" font-family="JetBrains Mono,monospace" font-size="8.5">${tm.size ? `|G|=${tm.size}` : ""}</text>
      </g>`;
    });

    // Plot each arm
    // Small deterministic x-jitter so tied dots don't completely occlude one another
    const jitterOrder = {};
    arms.forEach((a, i) => { jitterOrder[a] = (i - (arms.length - 1) / 2) * 5.2; });

    arms.forEach((arm, armIdx) => {
      const col = colorOf(arm, data.armsMeta);
      const validSegments = [];
      let currentSeg = [];

      tasks.forEach((t, idx) => {
        const fr = data.fraction[t]?.frontier?.[arm];
        const val = fr ? (mode === "unanimous" ? fr.unanimous : fr.majority) : null;
        const x = xOf(idx) + jitterOrder[arm];
        if (val !== null && val !== undefined) {
          currentSeg.push([x, yOf(val), t, val, fr]);
        } else {
          if (currentSeg.length) { validSegments.push(currentSeg); currentSeg = []; }
        }
      });
      if (currentSeg.length) validSegments.push(currentSeg);

      // Connecting lines across generalizing groups
      validSegments.forEach((seg) => {
        if (seg.length >= 2) {
          const d = seg.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
          html += `<path d="${d}" fill="none" stroke="${col}" stroke-width="2.5" stroke-opacity="0.88" stroke-linecap="round" stroke-linejoin="round"/>`;
        }
      });

      // Dots & Failure markers
      tasks.forEach((t, idx) => {
        const fr = data.fraction[t]?.frontier?.[arm];
        if (!fr) return;
        const val = mode === "unanimous" ? fr.unanimous : fr.majority;
        const x = xOf(idx) + jitterOrder[arm];
        const tm = data.tasksMeta[t] || { label: t };

        if (val !== null && val !== undefined) {
          const y = yOf(val);
          const cell = data.fraction[t]?.cells?.[arm]?.[`${val}`];
          const stepNote = cell?.heldMedianStep ? `<br>Median step to 99%: <strong>${cell.heldMedianStep}</strong>` : "";
          const tip = `Lowest training fraction (${mode}): <strong>${(val * 100).toFixed(1).replace(".0", "")}%</strong>${stepNote}<br>Click column to inspect ${esc(tm.label)} curves`;
          html += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="6" fill="${col}" stroke="#060911" stroke-width="1.8"
            class="frontier-point" data-task="${esc(t)}" style="cursor:pointer;"
            data-tip-title="${esc(arm)} on ${esc(tm.label)}" data-tip-body="${esc(tip)}"/>`;
        } else {
          // Place X cleanly in the top failure band
          const fy = pad.t + 26 + ((armIdx % 2) * 10 - 3);
          const reason = mode === "unanimous" && fr.majority !== null
            ? `Majority held at ${(fr.majority * 100).toFixed(0)}%, but not all 7/7 seeds unanimously.`
            : `Failed to generalize even at ${(fr.maxTried * 100).toFixed(0)}% training data.`;
          html += `<g class="frontier-point" data-task="${esc(t)}" style="cursor:pointer;"
            data-tip-title="${esc(arm)} on ${esc(tm.label)} · FAILED" data-tip-body="${esc(reason)}">
            <line x1="${(x - 4.5).toFixed(1)}" y1="${(fy - 4.5).toFixed(1)}" x2="${(x + 4.5).toFixed(1)}" y2="${(fy + 4.5).toFixed(1)}" stroke="${col}" stroke-width="2.3" stroke-linecap="round"/>
            <line x1="${(x + 4.5).toFixed(1)}" y1="${(fy - 4.5).toFixed(1)}" x2="${(x - 4.5).toFixed(1)}" y2="${(fy + 4.5).toFixed(1)}" stroke="${col}" stroke-width="2.3" stroke-linecap="round"/>
          </g>`;
        }
      });
    });

    // Y axis title
    html += `<text transform="rotate(-90)" x="${-(mainTop + mainH / 2)}" y="16" text-anchor="middle" fill="#7c8ea8" font-family="JetBrains Mono,monospace" font-size="10">Min Training Fraction (↓ better)</text>`;

    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = html;

    if (onSelectTask) {
      svg.querySelectorAll("[data-task]").forEach((el) => {
        el.addEventListener("click", () => onSelectTask(el.dataset.task));
      });
    }
  };

  /* ------------------------------------------------------------------------
     8. ASSOCIATIVITY SPEEDUP CHART (gsquare vs scrambled median steps)
     ------------------------------------------------------------------------ */
  Charts.renderSpeedRatioChart = function (svg, data) {
    if (!svg || !data) return;
    const tasks = data.taskOrder || [];
    const W = 590, H = 270;
    const pad = { l: 84, r: 144, t: 28, b: 24 };
    const iw = W - pad.l - pad.r;
    const ih = H - pad.t - pad.b;

    // For each task, find the lowest fraction where BOTH gsquare and scrambled hold (at least 4/7)
    const rows = [];
    tasks.forEach((t) => {
      const fObj = data.fraction[t];
      if (!fObj) return;
      const gCells = fObj.cells?.gsquare || {};
      const sCells = fObj.cells?.scrambled || {};
      const shared = (fObj.fractions || [])
        .filter((f) => {
          const gc = gCells[`${f}`], sc = sCells[`${f}`];
          return gc && sc && gc.heldMedianStep && sc.heldMedianStep && gc.seedsHolding >= 4 && sc.seedsHolding >= 4;
        })
        .sort((a, b) => a - b); // pick tightest shared fraction
      if (shared.length) {
        const f = shared[0];
        const gStep = gCells[`${f}`].heldMedianStep;
        const sStep = sCells[`${f}`].heldMedianStep;
        rows.push({
          task: t,
          label: data.tasksMeta[t]?.label || t,
          fraction: f,
          gStep,
          sStep,
          ratio: sStep / gStep,
        });
      }
    });

    if (!rows.length) return;
    const maxRatio = Math.max(12, ...rows.map((r) => r.ratio));
    const rowH = ih / rows.length;

    let html = `<text x="${pad.l}" y="15" fill="#7c8ea8" font-family="JetBrains Mono,monospace" font-size="9.5">Speedup: scrambled steps ÷ gsquare steps at tightest shared fraction</text>`;

    // Reference 1x line
    const x1 = pad.l + (1 / maxRatio) * iw;
    html += `<line x1="${x1.toFixed(1)}" y1="${pad.t}" x2="${x1.toFixed(1)}" y2="${H - pad.b}" stroke="rgba(148,163,184,0.35)" stroke-dasharray="3,3"/>`;

    rows.forEach((r, idx) => {
      const y = pad.t + idx * rowH + 4;
      const bh = Math.max(12, rowH - 9);
      const bw = Math.max(8, (r.ratio / maxRatio) * iw);
      const isStrong = r.ratio >= 3;
      const tip = `At <strong>${Math.round(r.fraction * 100)}%</strong> train data:<br>` +
        `gsquare median: <strong>${r.gStep} steps</strong><br>` +
        `scrambled median: <strong>${r.sStep} steps</strong><br>` +
        `Associativity speedup: <strong>${r.ratio.toFixed(1)}× faster</strong>`;

      html += `<text x="${pad.l - 10}" y="${y + bh * 0.74}" text-anchor="end" fill="#e2e8f0" font-family="Inter,sans-serif" font-size="11" font-weight="600">${esc(r.label)}</text>`;
      html += `<rect x="${pad.l}" y="${y}" width="${iw}" height="${bh}" rx="4" fill="rgba(148,163,184,0.07)"/>`;
      html += `<rect x="${pad.l}" y="${y}" width="${bw.toFixed(1)}" height="${bh}" rx="4"
        fill="${isStrong ? "#22d3ee" : "#38bdf8"}" fill-opacity="${isStrong ? "0.9" : "0.55"}"
        data-tip-title="${esc(r.label)} · Associativity Speedup" data-tip-body="${esc(tip)}"/>`;
      html += `<text x="${pad.l + bw + 7}" y="${y + bh * 0.74}" fill="${isStrong ? "#22d3ee" : "#94a3b8"}" font-family="JetBrains Mono,monospace" font-size="10" font-weight="600">${r.ratio.toFixed(1)}× (${r.gStep} vs ${r.sStep})</text>`;
    });

    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = html;
  };

  /* ------------------------------------------------------------------------
     7. Phase 3A: Spacetime & 4D Clifford Signature Bar Chart (s5_seq / oh_pose)
     ------------------------------------------------------------------------ */
  Charts.renderSpacetimeBarChart = function (svg, data, taskKey) {
    if (!svg || !data?.phases?.phase3_seq?.length) return;
    const rows = data.phases.phase3_seq
      .filter((r) => r[taskKey] && typeof r[taskKey].mean === "number")
      .slice()
      .sort((a, b) => b[taskKey].mean - a[taskKey].mean);
    if (!rows.length) return;

    const W = 560, H = 315;
    const pad = { l: 162, r: 96, t: 24, b: 22 };
    const iw = W - pad.l - pad.r;
    const ih = H - pad.t - pad.b;
    const rowH = ih / rows.length;

    const colorFor = (arm) => {
      if (arm.startsWith("geoglu[Cl(3,1)") || arm.startsWith("geoglu[Cl(1,3)") || arm.startsWith("geoglu[Cl(2,2)")) {
        return "#22d3ee";
      }
      if (arm.startsWith("geoglu[Cl(3,0)")) return "#34d399";
      if (arm.startsWith("geoglu[Cl(4,0)")) return "#a78bfa";
      if (arm.startsWith("scrambled")) return "#f59e0b";
      if (arm.startsWith("sandwich")) return "#fb7185";
      return "#94a3b8";
    };

    const taskLabel = taskKey === "s5_seq" ? "S₅ Sequences (N=2500, 3 seeds)" : "3D Oₕ Pose (N=2500, 3 seeds)";
    let html = `<text x="${pad.l}" y="14" fill="#7c8ea8" font-family="JetBrains Mono,monospace" font-size="9.5">${esc(taskLabel)} · Test Final Accuracy (mean ± std)</text>`;

    // Gridlines at 0.25, 0.50, 0.75, 1.00
    [0.25, 0.5, 0.75, 1.0].forEach((g) => {
      const gx = pad.l + g * iw;
      html += `<line x1="${gx.toFixed(1)}" y1="${pad.t}" x2="${gx.toFixed(1)}" y2="${H - pad.b}" stroke="rgba(148,163,184,0.12)" stroke-dasharray="${g === 1 ? "none" : "2,3"}"/>`;
      html += `<text x="${gx.toFixed(1)}" y="${H - 6}" text-anchor="middle" fill="#64748b" font-family="JetBrains Mono,monospace" font-size="8.5">${Math.round(g * 100)}%</text>`;
    });

    rows.forEach((r, idx) => {
      const m = r[taskKey].mean;
      const s = r[taskKey].std || 0;
      const y = pad.t + idx * rowH + 3;
      const bh = Math.max(11, rowH - 6);
      const bw = Math.max(4, Math.min(1, m) * iw);
      const col = colorFor(r.arm);
      const isIndef = r.arm.startsWith("geoglu[Cl(3,1)") || r.arm.startsWith("geoglu[Cl(1,3)") || r.arm.startsWith("geoglu[Cl(2,2)");
      const tip = `<strong>${esc(r.arm)}</strong><br>` +
        `Algebra: <strong>${esc(r.algebra)}</strong><br>` +
        `Test Final Acc: <strong>${(m * 100).toFixed(1)}% ± ${(s * 100).toFixed(1)}%</strong><br>` +
        `Params: <strong>${(r.params || 0).toLocaleString()}</strong> · Runtime: <strong>${r.timeSec ?? "—"}s</strong>`;

      html += `<text x="${pad.l - 8}" y="${y + bh * 0.75}" text-anchor="end" fill="${isIndef ? "#f8fafc" : "#cbd5e1"}" font-family="JetBrains Mono,monospace" font-size="9.2" font-weight="${isIndef ? "700" : "500"}">${esc(r.arm)}</text>`;
      html += `<rect x="${pad.l}" y="${y}" width="${iw}" height="${bh}" rx="3.5" fill="rgba(148,163,184,0.06)"/>`;
      html += `<rect x="${pad.l}" y="${y}" width="${bw.toFixed(1)}" height="${bh}" rx="3.5" fill="${col}" fill-opacity="${isIndef ? "0.92" : "0.72"}" data-tip-title="${esc(r.arm)}" data-tip-body="${esc(tip)}"/>`;

      if (s > 0.002) {
        const xLo = pad.l + Math.max(0, m - s) * iw;
        const xHi = pad.l + Math.min(1, m + s) * iw;
        const ym = y + bh / 2;
        html += `<line x1="${xLo.toFixed(1)}" y1="${ym.toFixed(1)}" x2="${xHi.toFixed(1)}" y2="${ym.toFixed(1)}" stroke="#f8fafc" stroke-width="1.3" stroke-opacity="0.8"/>`;
        html += `<line x1="${xLo.toFixed(1)}" y1="${(ym - 3).toFixed(1)}" x2="${xLo.toFixed(1)}" y2="${(ym + 3).toFixed(1)}" stroke="#f8fafc" stroke-width="1.1" stroke-opacity="0.8"/>`;
        html += `<line x1="${xHi.toFixed(1)}" y1="${(ym - 3).toFixed(1)}" x2="${xHi.toFixed(1)}" y2="${(ym + 3).toFixed(1)}" stroke="#f8fafc" stroke-width="1.1" stroke-opacity="0.8"/>`;
      }

      html += `<text x="${pad.l + iw + 8}" y="${y + bh * 0.75}" fill="${isIndef ? "#22d3ee" : "#94a3b8"}" font-family="JetBrains Mono,monospace" font-size="9.3" font-weight="${isIndef ? "700" : "500"}">${(m * 100).toFixed(1)}%±${(s * 100).toFixed(1)}</text>`;
    });

    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = html;
  };

  /* ------------------------------------------------------------------------
     8. Phase 2B + 3B: TinyStories ~3.1M Nano-LM (Pareto Scatter / Curves)
     ------------------------------------------------------------------------ */
  Charts.renderTinyStoriesChart = function (svg, data, mode) {
    if (!svg || !data?.phases) return;
    const p2 = data.phases.phase2_tinystories || { summary: [], checkpoints: [], curves: [] };
    const p3 = data.phases.phase3_tinystories || { summary: [], checkpoints: [], curves: [] };

    // Combine Phase 2B baselines + Phase 3B spacetime arms (deduplicating dense-geoglu[Cl(3,0)])
    const points = [];
    (p2.summary || []).forEach((r) => {
      if (r.arm === "dense-geoglu") return; // use Cl(3,0) from p3 (identical 6.39±0.01) or keep labeled
      const label = r.arm === "dense-sandwich" ? "sandwich[Cl(3,0)]"
        : r.arm === "scrambled-geoglu" ? "scrambled[D=8]"
        : r.arm;
      points.push({
        label,
        rawArm: r.arm,
        phase: "2B",
        ppl: r.bestValPpl?.mean,
        std: r.bestValPpl?.std || 0,
        toks: r.tokPerSec,
        timeSec: r.timeSec,
      });
    });
    (p3.summary || []).forEach((r) => {
      const label = r.arm
        .replace("dense-geoglu[", "geoglu[")
        .replace("dense-sandwich[", "sandwich[")
        .replace("scrambled-geoglu[Cl(4,0)]", "scrambled[D=16]");
      points.push({
        label,
        rawArm: r.arm,
        phase: "3B",
        ppl: r.bestValPpl?.mean,
        std: r.bestValPpl?.std || 0,
        toks: r.tokPerSec,
        timeSec: r.timeSec,
      });
    });

    const colorFor = (lbl) => {
      if (lbl.includes("Cl(3,1)") && lbl.startsWith("geoglu")) return "#22d3ee";
      if (lbl.includes("Cl(1,3)")) return "#38bdf8";
      if (lbl.includes("Cl(3,0)") && lbl.startsWith("geoglu")) return "#34d399";
      if (lbl.includes("Cl(4,0)")) return "#a78bfa";
      if (lbl.startsWith("scrambled")) return "#f59e0b";
      if (lbl.startsWith("sandwich")) return "#fb7185";
      if (lbl.includes("swiglu")) return "#e2e8f0";
      return "#94a3b8";
    };

    const W = 560, H = 300;
    const pad = { l: 54, r: 22, t: 26, b: 42 };
    const iw = W - pad.l - pad.r;
    const ih = H - pad.t - pad.b;

    if (mode === "curves") {
      // Sample-efficiency curve: Val PPL vs Tokens Seen (Phase 3B + SwiGLU/GELU from Phase 2B)
      const cps = p3.checkpoints?.length ? p3.checkpoints : p2.checkpoints;
      if (!cps?.length) return;
      const series = [];
      (p2.curves || []).forEach((c) => {
        if (c.arm === "dense-swiglu" || c.arm === "dense-gelu") {
          series.push({ label: c.arm, vals: c.ppls.map((p) => p?.mean) });
        }
      });
      (p3.curves || []).forEach((c) => {
        const label = c.arm
          .replace("dense-geoglu[", "geoglu[")
          .replace("dense-sandwich[", "sandwich[")
          .replace("scrambled-geoglu[Cl(4,0)]", "scrambled[D=16]");
        series.push({ label, vals: c.ppls.map((p) => p?.mean) });
      });

      const yMin = 6.0, yMax = 32.0;
      const xPos = (i) => pad.l + (i / Math.max(1, cps.length - 1)) * iw;
      const yPos = (v) => pad.t + (1 - (Math.log(Math.max(yMin, v)) - Math.log(yMin)) / (Math.log(yMax) - Math.log(yMin))) * ih;

      let html = `<text x="${pad.l}" y="15" fill="#7c8ea8" font-family="JetBrains Mono,monospace" font-size="9.5">TinyStories 3.1M LM · Val Perplexity (log scale, lower is better) vs. Tokens Seen</text>`;
      [6.5, 8, 10, 15, 25, 30].forEach((v) => {
        const y = yPos(v);
        html += `<line x1="${pad.l}" y1="${y.toFixed(1)}" x2="${W - pad.r}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.12)" stroke-dasharray="2,3"/>`;
        html += `<text x="${pad.l - 8}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="#64748b" font-family="JetBrains Mono,monospace" font-size="8.5">${v}</text>`;
      });
      cps.forEach((cp, idx) => {
        const x = xPos(idx);
        html += `<text x="${x.toFixed(1)}" y="${H - 18}" text-anchor="middle" fill="#64748b" font-family="JetBrains Mono,monospace" font-size="9">${esc(cp)}</text>`;
      });
      html += `<text x="${pad.l + iw / 2}" y="${H - 4}" text-anchor="middle" fill="#7c8ea8" font-family="JetBrains Mono,monospace" font-size="9">Tokens Seen (Colab L4, 2 seeds)</text>`;

      series.forEach((s) => {
        const col = colorFor(s.label);
        const pts = s.vals.map((v, i) => (v != null ? `${xPos(i).toFixed(1)},${yPos(v).toFixed(1)}` : null)).filter(Boolean);
        if (pts.length < 2) return;
        const isDash = s.label.startsWith("dense-") || s.label.startsWith("sandwich");
        html += `<polyline fill="none" stroke="${col}" stroke-width="${s.label.startsWith("geoglu") ? "2.3" : "1.7"}" ${isDash ? 'stroke-dasharray="4,3"' : ""} stroke-opacity="0.9" points="${pts.join(" ")}"/>`;
        const lastIdx = s.vals.length - 1;
        const lastV = s.vals[lastIdx];
        if (lastV != null) {
          const tip = `<strong>${esc(s.label)}</strong><br>` +
            cps.map((c, i) => `${c}: <strong>${s.vals[i]?.toFixed(2) ?? "—"}</strong> PPL`).join("<br>");
          html += `<circle cx="${xPos(lastIdx).toFixed(1)}" cy="${yPos(lastV).toFixed(1)}" r="4" fill="${col}" stroke="#0b1020" stroke-width="1.2" data-tip-title="${esc(s.label)}" data-tip-body="${esc(tip)}"/>`;
        }
      });

      // Compact inline legend
      let lx = pad.l + 8, ly = pad.t + 12;
      series.forEach((s) => {
        const col = colorFor(s.label);
        const w = s.label.length * 5.6 + 22;
        if (lx + w > W - pad.r) { lx = pad.l + 8; ly += 14; }
        html += `<circle cx="${lx}" cy="${ly - 3}" r="3.2" fill="${col}"/>`;
        html += `<text x="${lx + 7}" y="${ly}" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="8.2">${esc(s.label)}</text>`;
        lx += w;
      });

      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      svg.innerHTML = html;
      return;
    }

    // Default: Pareto Scatter (Val PPL vs Throughput K tok/s; bottom-right = faster & lower PPL = better!)
    const valid = points.filter((p) => p.ppl != null && p.toks != null);
    if (!valid.length) return;
    const xMin = 50, xMax = 680; // K tok/s
    const yMin = 6.32, yMax = 6.70; // Val PPL (inverted: lower PPL at top!)
    const xPos = (k) => pad.l + ((k - xMin) / (xMax - xMin)) * iw;
    const yPos = (ppl) => pad.t + ((ppl - yMin) / (yMax - yMin)) * ih;

    let html = `<text x="${pad.l}" y="15" fill="#7c8ea8" font-family="JetBrains Mono,monospace" font-size="9.5">TinyStories 3.1M LM · Quality vs. Speed (top-right = lower PPL &amp; faster)</text>`;
    // Highlight ideal corner
    html += `<rect x="${(pad.l + iw * 0.52).toFixed(1)}" y="${pad.t}" width="${(iw * 0.48).toFixed(1)}" height="${(ih * 0.36).toFixed(1)}" fill="rgba(34,211,238,0.05)" rx="6"/>`;
    html += `<text x="${W - pad.r - 6}" y="${pad.t + 13}" text-anchor="end" fill="#22d3ee" fill-opacity="0.7" font-family="JetBrains Mono,monospace" font-size="8.2">★ PARETO SWEET SPOT</text>`;

    [100, 200, 300, 400, 500, 600].forEach((k) => {
      const x = xPos(k);
      html += `<line x1="${x.toFixed(1)}" y1="${pad.t}" x2="${x.toFixed(1)}" y2="${H - pad.b}" stroke="rgba(148,163,184,0.1)" stroke-dasharray="2,3"/>`;
      html += `<text x="${x.toFixed(1)}" y="${H - 22}" text-anchor="middle" fill="#64748b" font-family="JetBrains Mono,monospace" font-size="8.5">${k}K</text>`;
    });
    [6.35, 6.40, 6.45, 6.55, 6.65].forEach((v) => {
      const y = yPos(v);
      html += `<line x1="${pad.l}" y1="${y.toFixed(1)}" x2="${W - pad.r}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.1)" stroke-dasharray="2,3"/>`;
      html += `<text x="${pad.l - 8}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="#64748b" font-family="JetBrains Mono,monospace" font-size="8.5">${v.toFixed(2)}</text>`;
    });
    html += `<text x="${pad.l + iw / 2}" y="${H - 6}" text-anchor="middle" fill="#7c8ea8" font-family="JetBrains Mono,monospace" font-size="9">Throughput (K tokens / sec on NVIDIA L4, torch.compile + bf16)</text>`;
    html += `<text x="14" y="${pad.t + ih / 2}" text-anchor="middle" fill="#7c8ea8" font-family="JetBrains Mono,monospace" font-size="9" transform="rotate(-90 14 ${pad.t + ih / 2})">Best Val PPL (↓ better)</text>`;

    // Custom label offsets to guarantee zero overlapping labels
    const labelOffsets = {
      "scrambled[D=16]": [8, -10],
      "geoglu[Cl(4,0)]": [8, -8],
      "geoglu[Cl(1,3)]": [8, 5],
      "scrambled[D=8]": [8, 19],
      "geoglu[Cl(3,1)]": [8, 4],
      "geoglu[Cl(3,0)]": [-8, -10],
      "dense-swiglu": [-10, -10],
      "dense-gelu": [-10, 14],
      "sandwich[Cl(3,1)]": [8, 4],
      "sandwich[Cl(3,0)]": [8, 4],
    };

    valid.forEach((p) => {
      const cx = xPos(p.toks / 1000);
      const cy = yPos(p.ppl);
      const col = colorFor(p.label);
      const isHighlight = p.label.startsWith("geoglu[Cl(3,0)") || p.label.startsWith("geoglu[Cl(3,1)");
      const [dx, dy] = labelOffsets[p.label] || [8, 4];
      const anchor = dx < 0 ? "end" : "start";
      const tip = `<strong>${esc(p.label)}</strong> (Phase ${p.phase})<br>` +
        `Best Val PPL: <strong>${p.ppl.toFixed(2)} ± ${p.std.toFixed(2)}</strong><br>` +
        `Throughput: <strong>${Math.round(p.toks).toLocaleString()} tok/s</strong> (${p.timeSec}s)`;

      html += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isHighlight ? "7.2" : "5.8"}" fill="${col}" fill-opacity="0.92" stroke="#0b1020" stroke-width="1.5" data-tip-title="${esc(p.label)}" data-tip-body="${esc(tip)}"/>`;
      html += `<text x="${(cx + dx).toFixed(1)}" y="${(cy + dy).toFixed(1)}" text-anchor="${anchor}" fill="${isHighlight ? "#f8fafc" : "#cbd5e1"}" font-family="JetBrains Mono,monospace" font-size="8.6" font-weight="${isHighlight ? "700" : "500"}">${esc(p.label)} (${p.ppl.toFixed(2)})</text>`;
    });

    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = html;
  };

  /* ------------------------------------------------------------------------
     9. Phase 4A / 4C: Clifford Attention Sequence Comparison Bar Chart
     ------------------------------------------------------------------------ */
  Charts.renderPhase4AttnChart = function (svg, data, viewKey) {
    if (!svg || !data?.phases) return;
    const is4C = viewKey.startsWith("4c_");
    const taskKey = viewKey.endsWith("oh_pose") ? "oh_pose" : "s5_seq";
    const src = is4C ? data.phases.phase4c_seq : data.phases.phase4a_seq;
    if (!src?.length) return;

    const rows = src
      .filter((r) => r[taskKey] && typeof r[taskKey].mean === "number")
      .slice()
      .sort((a, b) => b[taskKey].mean - a[taskKey].mean);
    if (!rows.length) return;

    const W = 560, H = is4C ? 275 : 345;
    const pad = { l: 196, r: 92, t: 24, b: 22 };
    const iw = W - pad.l - pad.r;
    const ih = H - pad.t - pad.b;
    const rowH = ih / rows.length;

    const colorFor = (arm) => {
      if (arm.includes("Cl(3,1)")) return "#22d3ee";
      if (arm.includes("geo") && !arm.includes("rope")) return "#34d399";
      if (arm.includes("rope")) return "#38bdf8";
      if (arm.includes("scrambled")) return "#f59e0b";
      if (arm.includes("sandwich")) return "#fb7185";
      if (arm.includes("diag")) return "#a78bfa";
      return "#94a3b8";
    };

    const subtitle = `${is4C ? "Phase 4C Balanced Gate (g=0.5 init)" : "Phase 4A Clifford Attention"} · ${taskKey === "s5_seq" ? "S₅ Sequences" : "3D Oₕ Pose"} (N=2500, 3 seeds)`;
    let html = `<text x="12" y="14" fill="#7c8ea8" font-family="JetBrains Mono,monospace" font-size="9.2">${esc(subtitle)}</text>`;

    [0.25, 0.5, 0.75, 1.0].forEach((g) => {
      const gx = pad.l + g * iw;
      html += `<line x1="${gx.toFixed(1)}" y1="${pad.t}" x2="${gx.toFixed(1)}" y2="${H - pad.b}" stroke="rgba(148,163,184,0.12)" stroke-dasharray="${g === 1 ? "none" : "2,3"}"/>`;
      html += `<text x="${gx.toFixed(1)}" y="${H - 6}" text-anchor="middle" fill="#64748b" font-family="JetBrains Mono,monospace" font-size="8.3">${Math.round(g * 100)}%</text>`;
    });

    rows.forEach((r, idx) => {
      const m = r[taskKey].mean;
      const s = r[taskKey].std || 0;
      const y = pad.t + idx * rowH + 2.5;
      const bh = Math.max(10, rowH - 5);
      const bw = Math.max(4, Math.min(1, m) * iw);
      const col = colorFor(r.arm);
      const isStar = r.arm.includes("geo") && r.arm.includes("Cl(3,1)") && !r.arm.includes("rope");
      const tip = `<strong>${esc(r.arm)}</strong> (${esc(r.group)})<br>` +
        `ID Test Final: <strong>${(m * 100).toFixed(1)}% ± ${(s * 100).toFixed(1)}%</strong><br>` +
        `Params: <strong>${(r.params || 0).toLocaleString()}</strong> · Runtime: <strong>${r.timeSec ?? "—"}s</strong>`;

      html += `<text x="${pad.l - 7}" y="${y + bh * 0.76}" text-anchor="end" fill="${isStar ? "#f8fafc" : "#cbd5e1"}" font-family="JetBrains Mono,monospace" font-size="8.6" font-weight="${isStar ? "700" : "500"}">${esc(r.arm)}</text>`;
      html += `<rect x="${pad.l}" y="${y}" width="${iw}" height="${bh}" rx="3" fill="rgba(148,163,184,0.06)"/>`;
      html += `<rect x="${pad.l}" y="${y}" width="${bw.toFixed(1)}" height="${bh}" rx="3" fill="${col}" fill-opacity="${isStar ? "0.95" : "0.75"}" data-tip-title="${esc(r.arm)}" data-tip-body="${esc(tip)}"/>`;

      if (s > 0.002) {
        const xLo = pad.l + Math.max(0, m - s) * iw;
        const xHi = pad.l + Math.min(1, m + s) * iw;
        const ym = y + bh / 2;
        html += `<line x1="${xLo.toFixed(1)}" y1="${ym.toFixed(1)}" x2="${xHi.toFixed(1)}" y2="${ym.toFixed(1)}" stroke="#f8fafc" stroke-width="1.2" stroke-opacity="0.8"/>`;
      }

      html += `<text x="${pad.l + iw + 7}" y="${y + bh * 0.76}" fill="${isStar ? "#22d3ee" : "#94a3b8"}" font-family="JetBrains Mono,monospace" font-size="8.8" font-weight="${isStar ? "700" : "500"}">${(m * 100).toFixed(1)}%±${(s * 100).toFixed(1)}</text>`;
    });

    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = html;
  };

  /* ------------------------------------------------------------------------
     10. Phase 4C: TinyStories Gated PPL Bar / Learned Blend-Gate Heatmap (g_h)
     ------------------------------------------------------------------------ */
  Charts.renderPhase4TinyStoriesViz = function (svg, data, mode) {
    if (!svg || !data?.phases) return;
    const W = 560, H = 290;

    if (mode === "gates") {
      const tsGates = data.phases.phase4c_gates?.tinystories?.["geo-gate+dense-swiglu[Cl(3,1)]"] || [];
      const seqGates = data.phases.phase4c_gates?.seq?.["geo-gate[Cl(3,1)] + swiglu@s5_seq"] || [];
      if (!tsGates.length) return;

      const pad = { l: 54, r: 20, t: 36, b: 36 };
      let html = `<text x="12" y="15" fill="#7c8ea8" font-family="JetBrains Mono,monospace" font-size="9.0">Learned Per-Head Blend Gate g_h = σ(γ_h) · Violet &lt;0.45 (Copy) vs Cyan &gt;0.50 (Clifford)</text>`;

      const gateColor = (g) => {
        if (g < 0.445) return "#818cf8"; // dedicated copy head!
        if (g < 0.485) return "#64748b"; // slight copy lean
        if (g < 0.515) return "#38bdf8"; // balanced / active Clifford
        if (g < 0.55) return "#22d3ee"; // strong Clifford
        return "#34d399"; // very strong Clifford
      };

      // Left panel: TinyStories (6 layers × 12 Cl(3,1) multivector heads, grouped in pairs per attn head)
      const lx = pad.l, ly = pad.t + 10, lw = 315, lh = 178;
      html += `<text x="${lx}" y="${ly - 7}" fill="#e2e8f0" font-family="Inter,sans-serif" font-size="10.5" font-weight="600">TinyStories LM (6 Layers × 6 Attn Heads)</text>`;
      const cols = 12;
      const cw = lw / cols;
      const rh = lh / tsGates.length;
      tsGates.forEach((L, ri) => {
        const y = ly + ri * rh;
        html += `<text x="${lx - 7}" y="${y + rh * 0.66}" text-anchor="end" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="9">L${L.layer}</text>`;
        L.gates.forEach((g, ci) => {
          const x = lx + ci * cw;
          const attnHead = Math.floor(ci / 2);
          const role = g < 0.445 ? "Dedicated Copy / Induction Head" : g > 0.50 ? "Clifford Composition Head" : "Balanced Hybrid";
          const tip = `<strong>TinyStories L${L.layer} · Attn Head ${attnHead} (mv ${ci % 2})</strong><br>Gate g_h = <strong>${g.toFixed(3)}</strong><br>Role: <strong>${role}</strong>`;
          html += `<rect x="${(x + 1.5).toFixed(1)}" y="${(y + 2).toFixed(1)}" width="${(cw - 3).toFixed(1)}" height="${(rh - 4).toFixed(1)}" rx="3.5" fill="${gateColor(g)}" fill-opacity="0.88" data-tip-title="TinyStories L${L.layer} Head ${attnHead}" data-tip-body="${esc(tip)}"/>`;
          if (g < 0.445 || g > 0.515) {
            html += `<text x="${(x + cw / 2).toFixed(1)}" y="${(y + rh * 0.64).toFixed(1)}" text-anchor="middle" fill="#0b1020" font-family="JetBrains Mono,monospace" font-size="7.4" font-weight="700">${g.toFixed(2).slice(1)}</text>`;
          }
        });
        // Subtle separator every 2 mvs (= 1 attention head)
        for (let ah = 1; ah < 6; ah++) {
          const sx = lx + ah * 2 * cw;
          html += `<line x1="${sx.toFixed(1)}" y1="${ly}" x2="${sx.toFixed(1)}" y2="${ly + lh}" stroke="#0b1020" stroke-width="1.6"/>`;
        }
      });
      for (let ah = 0; ah < 6; ah++) {
        html += `<text x="${(lx + (ah * 2 + 1) * cw).toFixed(1)}" y="${ly + lh + 13}" text-anchor="middle" fill="#64748b" font-family="JetBrains Mono,monospace" font-size="8.2">H${ah}</text>`;
      }

      // Right panel: S5_seq (3 layers × 4 Cl(3,1) heads — ALL > 0.50!)
      const rx = lx + lw + 36, rw = W - rx - pad.r;
      html += `<text x="${rx}" y="${ly - 7}" fill="#22d3ee" font-family="Inter,sans-serif" font-size="10.5" font-weight="600">S₅ Group (All &gt; 0.50)</text>`;
      if (seqGates.length) {
        const scw = rw / 4;
        const srh = lh / seqGates.length;
        seqGates.forEach((L, ri) => {
          const y = ly + ri * srh;
          html += `<text x="${rx - 6}" y="${y + srh * 0.58}" text-anchor="end" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="9">L${L.layer}</text>`;
          L.gates.forEach((g, ci) => {
            const x = rx + ci * scw;
            const tip = `<strong>S₅ Seq L${L.layer} · Head ${ci}</strong><br>Gate g_h = <strong>${g.toFixed(3)}</strong><br>Every head pushes &gt;0.50 toward Minkowski composition!`;
            html += `<rect x="${(x + 2).toFixed(1)}" y="${(y + 4).toFixed(1)}" width="${(scw - 4).toFixed(1)}" height="${(srh - 8).toFixed(1)}" rx="4" fill="${gateColor(g)}" fill-opacity="0.92" data-tip-title="S₅ Seq L${L.layer} Head ${ci}" data-tip-body="${esc(tip)}"/>`;
            html += `<text x="${(x + scw / 2).toFixed(1)}" y="${(y + srh * 0.56).toFixed(1)}" text-anchor="middle" fill="#0b1020" font-family="JetBrains Mono,monospace" font-size="8.5" font-weight="700">${g.toFixed(2)}</text>`;
          });
        });
      }

      // Color legend at bottom (compact so it stays well inside W=560)
      const leg = [
        ["#818cf8", "<0.44 Copy"],
        ["#64748b", "0.45–0.48 Hybrid"],
        ["#38bdf8", "0.49–0.51 Bal."],
        ["#22d3ee", "0.52–0.55 Cliff."],
        ["#34d399", ">0.55 Strong"],
      ];
      let lgx = 26;
      leg.forEach(([c, lbl]) => {
        html += `<rect x="${lgx}" y="${H - 17}" width="9" height="9" rx="2" fill="${c}"/>`;
        html += `<text x="${lgx + 13}" y="${H - 9}" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="8">${lbl}</text>`;
        lgx += lbl.length * 5.0 + 22;
      });

      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      svg.innerHTML = html;
      return;
    }

    // Default mode === "ppl": Phase 4C TinyStories Final Val PPL Horizontal Bar Chart (lower is better!)
    const summary = data.phases.phase4c_tinystories?.summary || [];
    if (!summary.length) return;
    const rows = summary
      .filter((r) => r.bestValPpl?.mean != null)
      .slice()
      .sort((a, b) => a.bestValPpl.mean - b.bestValPpl.mean);

    const pad = { l: 204, r: 98, t: 28, b: 26 };
    const iw = W - pad.l - pad.r;
    const ih = H - pad.t - pad.b;
    const rowH = ih / rows.length;
    const pMin = 6.26, pMax = 6.46;
    const xPos = (v) => pad.l + Math.max(0, Math.min(1, (v - pMin) / (pMax - pMin))) * iw;

    const colorFor = (arm) => {
      if (arm.includes("geo-gate+dense-swiglu[Cl(3,1)]")) return "#22d3ee";
      if (arm.includes("geo-gate+dense-geoglu[Cl(3,1)]")) return "#38bdf8";
      if (arm.includes("geo-gate+dense-swiglu[Cl(3,0)]")) return "#34d399";
      if (arm.includes("diag-res-gate")) return "#a78bfa";
      if (arm.includes("scrambled")) return "#f59e0b";
      return "#94a3b8";
    };

    let html = `<text x="12" y="16" fill="#7c8ea8" font-family="JetBrains Mono,monospace" font-size="9.0">Phase 4C TinyStories (~3.1M params, 49.2M toks) · Best Val PPL (lower = better)</text>`;
    [6.30, 6.34, 6.38, 6.42].forEach((v) => {
      const gx = xPos(v);
      html += `<line x1="${gx.toFixed(1)}" y1="${pad.t}" x2="${gx.toFixed(1)}" y2="${H - pad.b}" stroke="rgba(148,163,184,0.13)" stroke-dasharray="2,3"/>`;
      html += `<text x="${gx.toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="#64748b" font-family="JetBrains Mono,monospace" font-size="8.5">${v.toFixed(2)}</text>`;
    });

    rows.forEach((r, idx) => {
      const m = r.bestValPpl.mean;
      const s = r.bestValPpl.std || 0;
      const y = pad.t + idx * rowH + 4;
      const bh = Math.max(14, rowH - 8);
      const bw = Math.max(8, xPos(m) - pad.l);
      const col = colorFor(r.arm);
      const isBest = idx === 0;
      const lbl = r.arm.replace("+dense-", " + ").replace("[Cl(3,0)]", "[3,0]").replace("[Cl(3,1)]", "[3,1]").replace("[Cl(4,0)]", "[4,0]");
      const stdTxt = s > 0 ? `±${s.toFixed(2)}` : "";
      const tip = `<strong>${esc(r.arm)}</strong><br>Best Val PPL: <strong>${m.toFixed(2)}${stdTxt}</strong><br>Best Val Loss: <strong>${r.bestValLoss?.mean?.toFixed(4) ?? "—"}</strong><br>Params: <strong>${esc(r.params)}</strong>`;

      html += `<text x="${pad.l - 8}" y="${y + bh * 0.72}" text-anchor="end" fill="${isBest ? "#f8fafc" : "#cbd5e1"}" font-family="JetBrains Mono,monospace" font-size="8.8" font-weight="${isBest ? "700" : "500"}">${esc(lbl)}</text>`;
      html += `<rect x="${pad.l}" y="${y}" width="${iw}" height="${bh}" rx="4" fill="rgba(148,163,184,0.06)"/>`;
      html += `<rect x="${pad.l}" y="${y}" width="${bw.toFixed(1)}" height="${bh}" rx="4" fill="${col}" fill-opacity="${isBest ? "0.95" : "0.78"}" data-tip-title="${esc(lbl)}" data-tip-body="${esc(tip)}"/>`;
      if (s > 0.002) {
        const xLo = xPos(m - s), xHi = xPos(m + s), ym = y + bh / 2;
        html += `<line x1="${xLo.toFixed(1)}" y1="${ym.toFixed(1)}" x2="${xHi.toFixed(1)}" y2="${ym.toFixed(1)}" stroke="#f8fafc" stroke-width="1.3"/>`;
      }
      html += `<text x="${pad.l + iw + 8}" y="${y + bh * 0.72}" fill="${isBest ? "#22d3ee" : "#cbd5e1"}" font-family="JetBrains Mono,monospace" font-size="9.2" font-weight="${isBest ? "700" : "500"}">${m.toFixed(2)}${stdTxt}${isBest ? " ★" : ""}</text>`;
    });

    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = html;
  };

  global.GDNN_CHARTS = Charts;
})(window);
