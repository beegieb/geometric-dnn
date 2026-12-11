/* ==========================================================================
   geometric-dnn — Interactive Presentation Controller (Dynamic from GDNN_DATA)
   ========================================================================== */

(function (global) {
  "use strict";

  let DATA = global.GDNN_DATA || null;

  const state = {
    archArm: "gsquare",
    exp1Task: "s5",
    exp1Metric: "test",
    exp1ShowSeeds: true,
    exp1HiddenArms: new Set(),
    exp1CutoffStep: null,
    exp1Playing: false,
    exp1PlayRaf: null,

    frontierMode: "majority",
    frontierHiddenArms: new Set(),
    selectedGroup: "f110",
    selectedFraction: null,
    heatmapView: "held", // "held" | "acc" | "hp"
    fracMetric: "test",
    fracShowSeeds: true,

    phase3Task: "s5_seq",
    phaseTableView: "oh_pose",
    tsChartMode: "pareto",
    phase4AttnView: "4c_s5_seq",
    phase4TsMode: "ppl",

    deckMode: false,
    currentSlideIdx: 0,
  };

  /* ------------------------------------------------------------------------
     Global Tooltip Helper
     ------------------------------------------------------------------------ */
  const tooltipEl = document.getElementById("global-tooltip");
  const Tooltip = {
    show(e, title, htmlBody) {
      if (!tooltipEl) return;
      tooltipEl.innerHTML = `<div class="tooltip-title">${title}</div><div>${htmlBody}</div>`;
      tooltipEl.classList.add("visible");
      this.move(e);
    },
    move(e) {
      if (!tooltipEl) return;
      const pad = 14;
      let x = e.clientX + pad;
      let y = e.clientY + pad;
      const r = tooltipEl.getBoundingClientRect();
      if (x + r.width > window.innerWidth - 10) x = e.clientX - r.width - pad;
      if (y + r.height > window.innerHeight - 10) y = e.clientY - r.height - pad;
      tooltipEl.style.left = `${Math.max(8, x)}px`;
      tooltipEl.style.top = `${Math.max(8, y)}px`;
    },
    hide() {
      if (tooltipEl) tooltipEl.classList.remove("visible");
    },
  };
  global.GDNN_TOOLTIP = Tooltip;

  document.addEventListener("mousemove", (e) => {
    const target = e.target.closest("[data-tip-title]");
    if (target) {
      Tooltip.show(e, target.dataset.tipTitle, target.dataset.tipBody || "");
    } else if (!e.target.closest(".hover-capture")) {
      Tooltip.hide();
    }
  });

  function esc(str) {
    return String(str).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function armColor(arm) {
    return DATA?.armsMeta?.[arm]?.color || "#94a3b8";
  }

  function fmtPct(f) {
    if (f == null) return "—";
    const p = f * 100;
    return Number.isInteger(p) ? `${p}%` : `${p.toFixed(1)}%`;
  }

  /* ------------------------------------------------------------------------
     KPI Strip & Metadata Header
     ------------------------------------------------------------------------ */
  function renderHeaderAndKPIs() {
    if (!DATA) return;
    const m = DATA.meta;

    const statusBadge = document.getElementById("data-status-label");
    if (statusBadge) {
      statusBadge.textContent = `${m.totalRunsIngested.toLocaleString()} runs · ${m.git.commit}`;
    }

    const modalMeta = document.getElementById("modal-data-meta");
    if (modalMeta) {
      modalMeta.innerHTML =
        `<div><strong>Generated:</strong> ${esc(m.generatedAt)}</div>` +
        `<div><strong>Git commit:</strong> <code>${esc(m.git.commit)}</code> (${esc(m.git.branch)})</div>` +
        `<div><strong>Ingested:</strong> ${m.totalRunsIngested.toLocaleString()} total runs across ${m.fractionTaskCount} groups & ${m.armCount} arms (${DATA.armOrder.join(", ")})</div>`;
    }

    // Count how many groups each arm generalizes on (majority)
    const tasks = DATA.taskOrder || [];
    const gsSolved = tasks.filter((t) => DATA.fraction[t]?.frontier?.gsquare && !DATA.fraction[t].frontier.gsquare.failed).length;
    const reluSolved = tasks.filter((t) => DATA.fraction[t]?.frontier?.relu && !DATA.fraction[t].frontier.relu.failed).length;
    const s5Speedup = (() => {
      const s5 = DATA.exp1?.s5?.arms;
      if (s5?.gsquare?.heldMedianStep && s5?.square?.heldMedianStep) {
        return `${(s5.square.heldMedianStep / s5.gsquare.heldMedianStep).toFixed(1)}×`;
      }
      return "4.5×";
    })();

    const kpiStrip = document.getElementById("hero-kpi-strip");
    if (kpiStrip) {
      kpiStrip.innerHTML = `
        <div class="kpi-card">
          <div class="kpi-value accent-cyan">${gsSolved} / ${tasks.length}</div>
          <div class="kpi-label">Finite groups generalized by <code>gsquare</code> (vs ${reluSolved}/${tasks.length} for <code>relu</code>)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-value accent-emerald">${s5Speedup}</div>
          <div class="kpi-label">Faster grokking on S₅ vs <code>square</code> (200 vs 900 steps)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-value accent-amber">0 extra</div>
          <div class="kpi-label">Block parameters — pure algebraic inductive bias at width 256</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-value accent-violet">${m.totalRunsIngested.toLocaleString()}</div>
          <div class="kpi-label">Controlled training runs ingested live from <code>results/</code></div>
        </div>
      `;
    }
  }

  /* ------------------------------------------------------------------------
     Section 2: Interactive Architecture Arms
     ------------------------------------------------------------------------ */
  function renderArchArms() {
    const grid = document.getElementById("arch-arm-cards");
    if (!grid || !DATA) return;

    const coreArms = DATA.armOrder.filter((a) => DATA.armsMeta[a]);
    grid.innerHTML = coreArms.map((arm) => {
      const meta = DATA.armsMeta[arm];
      const active = state.archArm === arm ? "active" : "";
      return `
        <button class="arm-card ${active}" data-arch-arm="${esc(arm)}" style="--arm-color:${meta.color}">
          <div class="arm-card-top">
            <span class="arm-badge">${esc(meta.label)}</span>
            <span class="arm-tag">${esc(meta.category)}</span>
          </div>
          <div class="arm-formula">${esc(meta.formula)}</div>
          <div class="arm-desc">${esc(meta.short)}</div>
        </button>
      `;
    }).join("");

    grid.querySelectorAll("[data-arch-arm]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.archArm = btn.dataset.archArm;
        renderArchArms();
        updateArchExplain();
      });
    });

    updateArchExplain();
  }

  function updateArchExplain() {
    const el = document.getElementById("arch-arm-detail");
    if (!el) return;
    const notes = {
      gsquare: `<strong>Geometric Square (<code>gsquare</code>):</strong> Maps <code>h = Eₐ[a] + E_b[b] ∈ ℝ²⁵⁶</code> orthogonally into a 16×16 real matrix <code>X = Xₐ + X_b</code> via the Clifford algebra isomorphism <code>Cl(8,0) ≅ M₁₆(ℝ)</code>, computes <code>X² / √16 = (Xₐ² + X_b² + XₐX_b + X_bXₐ) / 4</code>, and maps back. Because matrix multiplication is <strong>associative and non-commutative</strong>, multi-dimensional group homomorphisms <code>ρ(ab) = ρ(a)ρ(b)</code> fit natively into the cross-term <code>XₐX_b</code> with zero block parameters.`,
      scrambled: `<strong>Scrambled Control (<code>scrambled</code>):</strong> Computes the exact same <code>16³ = 4,096</code> bilinear matrix taps <code>Σₖ sᵢⱼₖ Xᵢₖ Xₖⱼ / √16</code>, except every structure constant carries an independent fixed random sign <code>sᵢⱼₖ ∈ {±1}</code> (fresh per seed). It preserves parameter count (0), degree-2 mixing density, and output variance — but <strong>destroys associativity</strong>. Any gap between <code>gsquare</code> and <code>scrambled</code> isolates true algebraic structure!`,
      square: `<strong>Coordinate Square (<code>square</code>):</strong> Applies <code>hᵢ ↦ hᵢ²</code> independently to each of the 256 hidden coordinates, yielding <code>aᵢ² + bᵢ² + 2aᵢbᵢ</code>. This is ideal for 1D commutative Fourier characters (why it wins on <code>ℤ₁₁₃</code> at 17.5%!), but because every cross-term <code>aᵢbᵢ</code> is purely scalar and commutative, representing non-Abelian matrix products requires awkward distributed workarounds.`,
      relu: `<strong>Coordinate ReLU (<code>relu</code>):</strong> Standard 1-hidden-layer MLP nonlinearity <code>max(0, Eₐ[a] + E_b[b])</code>. Relies on piecewise-linear kinks to approximate bilinear products indirectly. While sufficient for Abelian groups and 2D dihedral rotations, it collapses completely across every group with irreducible representations of dimension <code>d ≥ 3</code>.`,
    };
    el.innerHTML = notes[state.archArm] || `<strong>${esc(state.archArm)}:</strong> Custom experimental block arm loaded dynamically from <code>results/</code>.`;
  }

  /* ------------------------------------------------------------------------
     Section 3: Experiment 1 — Grokking & Mechanistic Diagnostics
     ------------------------------------------------------------------------ */
  function renderExp1Tabs() {
    const wrap = document.getElementById("exp1-task-tabs");
    if (!wrap || !DATA) return;
    const expNames = Object.keys(DATA.exp1 || {});
    if (!expNames.length) return;
    if (!DATA.exp1[state.exp1Task]) state.exp1Task = expNames[0];

    wrap.innerHTML = expNames.map((name) => {
      const tm = DATA.tasksMeta[name] || { label: name };
      const frac = DATA.exp1[name].trainFraction;
      const active = state.exp1Task === name ? "active" : "";
      return `<button class="seg-btn ${active}" data-exp1-task="${esc(name)}">${esc(tm.label)} (${esc(name)}, ${fmtPct(frac)} train)</button>`;
    }).join("");

    wrap.querySelectorAll("[data-exp1-task]").forEach((btn) => {
      btn.addEventListener("click", () => {
        stopExp1Playback();
        state.exp1Task = btn.dataset.exp1Task;
        state.exp1CutoffStep = null;
        renderExp1Section();
      });
    });
  }

  function getExp1MaxStep(expObj) {
    // Pick a crisp display horizon: cover all converging curves nicely without squishing into a 20k failure tail
    const heldMax = Math.max(
      1200,
      ...Object.values(expObj.arms || {}).map((a) => (a.heldMaxStep ? a.heldMaxStep + 600 : 0))
    );
    return Math.min(4000, Math.ceil(heldMax / 250) * 250);
  }

  function renderExp1Legend(expObj) {
    const leg = document.getElementById("exp1-legend");
    if (!leg) return;
    leg.innerHTML = (expObj.armOrder || []).map((arm) => {
      const col = armColor(arm);
      const dimmed = state.exp1HiddenArms.has(arm) ? "dimmed" : "";
      return `<span class="legend-item ${dimmed}" data-toggle-exp1-arm="${esc(arm)}">
        <span class="legend-swatch" style="background:${col}"></span>${esc(arm)}
      </span>`;
    }).join("");

    leg.querySelectorAll("[data-toggle-exp1-arm]").forEach((el) => {
      el.addEventListener("click", () => {
        const a = el.dataset.toggleExp1Arm;
        if (state.exp1HiddenArms.has(a)) state.exp1HiddenArms.delete(a);
        else state.exp1HiddenArms.add(a);
        renderExp1ChartOnly();
        renderExp1Legend(expObj);
      });
    });
  }

  function renderExp1ChartOnly() {
    const expObj = DATA?.exp1?.[state.exp1Task];
    if (!expObj) return;
    const maxStep = getExp1MaxStep(expObj);
    const slider = document.getElementById("exp1-step-slider");
    const readout = document.getElementById("exp1-step-readout");
    if (slider) {
      slider.max = String(maxStep);
      slider.value = String(state.exp1CutoffStep ?? maxStep);
    }
    if (readout) {
      readout.textContent = state.exp1CutoffStep === null || state.exp1CutoffStep >= maxStep
        ? `Step: All (≤${maxStep})`
        : `Step: ${state.exp1CutoffStep}`;
    }

    global.GDNN_CHARTS.renderGrokkingChart(
      document.getElementById("exp1-grokking-svg"),
      expObj.arms,
      DATA.armsMeta,
      {
        metric: state.exp1Metric,
        showSeeds: state.exp1ShowSeeds,
        hiddenArms: state.exp1HiddenArms,
        cutoffStep: state.exp1CutoffStep,
        maxStepOverride: maxStep,
      }
    );
  }

  function stopExp1Playback() {
    state.exp1Playing = false;
    if (state.exp1PlayRaf) cancelAnimationFrame(state.exp1PlayRaf);
    state.exp1PlayRaf = null;
    const btn = document.getElementById("exp1-play-btn");
    if (btn) btn.textContent = "▶ Animate Grokking";
  }

  function toggleExp1Playback() {
    if (state.exp1Playing) {
      stopExp1Playback();
      return;
    }
    const expObj = DATA?.exp1?.[state.exp1Task];
    if (!expObj) return;
    const maxStep = getExp1MaxStep(expObj);
    state.exp1Playing = true;
    if (state.exp1CutoffStep === null || state.exp1CutoffStep >= maxStep) {
      state.exp1CutoffStep = 50;
    }
    const btn = document.getElementById("exp1-play-btn");
    if (btn) btn.textContent = "⏸ Pause";

    let last = performance.now();
    function tick(now) {
      if (!state.exp1Playing) return;
      const dt = (now - last) * 0.001;
      last = now;
      state.exp1CutoffStep = Math.min(maxStep, Math.round(state.exp1CutoffStep + dt * (maxStep / 4.2)));
      renderExp1ChartOnly();
      if (state.exp1CutoffStep >= maxStep) {
        state.exp1CutoffStep = null;
        renderExp1ChartOnly();
        stopExp1Playback();
      } else {
        state.exp1PlayRaf = requestAnimationFrame(tick);
      }
    }
    state.exp1PlayRaf = requestAnimationFrame(tick);
  }

  function renderExp1Section() {
    renderExp1Tabs();
    const expObj = DATA?.exp1?.[state.exp1Task];
    if (!expObj) return;

    renderExp1Legend(expObj);
    renderExp1ChartOnly();

    // Performance Table
    const tbody = document.getElementById("exp1-perf-tbody");
    if (tbody) {
      tbody.innerHTML = (expObj.armOrder || []).map((arm) => {
        const a = expObj.arms[arm];
        const col = armColor(arm);
        const stepStr = a.heldMedianStep != null
          ? `<strong>${a.heldMedianStep}</strong> <span style="color:#7c8ea8">(${a.heldMinStep}–${a.heldMaxStep})</span>`
          : `<span style="color:#fb7185">never</span>`;
        const holdCol = a.seedsHolding === a.seedsTotal ? "#34d399" : (a.seedsHolding === 0 ? "#fb7185" : "#f59e0b");
        return `
          <tr>
            <td><span class="pill" style="background:${col}1f;color:${col}"><span class="pill-dot" style="background:${col}"></span>${esc(arm)}</span></td>
            <td class="num">${a.lr ?? "—"}, ${a.wd ?? "—"}</td>
            <td class="num">${stepStr}</td>
            <td class="num" style="color:${holdCol};font-weight:600">${a.seedsHolding}/${a.seedsTotal}</td>
            <td class="num">${a.meanFinalTestAcc != null ? (a.meanFinalTestAcc * 100).toFixed(2) + "%" : "—"}</td>
          </tr>
        `;
      }).join("");
    }

    // Mechanistic Representation Panel (adapts dynamically to modadd Fourier vs s5 Irreps!)
    const diag = expObj.diagnostics || {};
    const reprTitle = document.getElementById("exp1-repr-title");
    const reprSub = document.getElementById("exp1-repr-sub");
    const reprSvg = document.getElementById("exp1-repr-svg");
    const reprNote = document.getElementById("exp1-repr-note");

    if (diag.irreps) {
      if (reprTitle) reprTitle.textContent = "S₅ Irreducible Representation Energy";
      if (reprSub) reprSub.textContent = "Share of learned embedding energy projecting onto each of the 7 irreps of S₅";
      global.GDNN_CHARTS.renderIrrepChart(reprSvg, diag.irreps, DATA.armsMeta);
      if (reprNote) {
        reprNote.innerHTML = `<strong>Key finding:</strong> <code>square</code> remains nearly flat like untrained noise. In stark contrast, <code>gsquare</code> concentrates <strong>74%</strong> of its representation into the non-Abelian <strong>standard (dim 4, 35%)</strong> and <strong>dim 5 (39%)</strong> irreps, while <code>scrambled</code> shifts into a completely different signed subspace (<code>std×sign</code> 55% + <code>dim 5×sign</code> 27%).`;
      }
    } else if (diag.frequency) {
      if (reprTitle) reprTitle.textContent = "Fourier Spectral Sparsity (ℤ₁₁₃)";
      if (reprSub) reprSub.textContent = "Participation ratio of token embedding energy across all 56 non-DC frequencies";
      global.GDNN_CHARTS.renderFourierChart(reprSvg, diag.frequency, DATA.armsMeta);
      if (reprNote) {
        reprNote.innerHTML = `<strong>Key finding:</strong> Even on commutative modular addition where <code>square</code> generalizes fast, <code>relu</code> (50.9 freq) and <code>square</code> (49.8 freq) stay spectrally diffuse. Meanwhile <code>gsquare</code> collapses into just <strong>7.1 effective frequencies</strong> (<strong>81%</strong> of all energy in the top 5!).`;
      }
    } else if (reprSvg) {
      reprSvg.innerHTML = `<text x="260" y="120" text-anchor="middle" fill="#7c8ea8" font-family="JetBrains Mono,monospace" font-size="11">Representation breakdown available once models are analyzed in report.md.</text>`;
    }

    // Linear CKA Heatmap
    const ckaWrap = document.getElementById("exp1-cka-wrap");
    const ckaNote = document.getElementById("exp1-cka-note");
    if (ckaWrap) {
      if (diag.cka) {
        global.GDNN_CHARTS.renderCKAHeatmap(ckaWrap, diag.cka, DATA.armsMeta);
        if (ckaNote) {
          if (state.exp1Task === "s5") {
            ckaNote.innerHTML = `On <code>S₅</code>, <code>gsquare</code> and <code>scrambled</code> have a near-zero cross-CKA of <strong>0.04</strong> despite both hitting 100% accuracy—confirming they discover structurally distinct algebraic circuits, while each arm is consistent across seeds (<code>0.24</code> / <code>0.27</code>).`;
          } else if (state.exp1Task === "modadd") {
            ckaNote.innerHTML = `On <code>ℤ₁₁₃</code>, <code>relu</code> and <code>square</code> show higher cross-seed consistency (<code>0.42</code>) because they spread across ~50 frequencies, whereas <code>gsquare</code> and <code>scrambled</code> each select a sparse subset of ~7 frequencies per seed (lower seed-to-seed CKA of <code>0.11–0.12</code>).`;
          } else {
            ckaNote.innerHTML = `Linear CKA measures representation alignment across fresh seeds (diagonal) and across different architectural blocks (off-diagonal).`;
          }
        }
      } else {
        ckaWrap.innerHTML = `<p class="card-subtitle">CKA matrix not yet recorded for this task.</p>`;
        if (ckaNote) ckaNote.textContent = "";
      }
    }

    // gsquare internal mechanics
    global.GDNN_CHARTS.renderGSquareMechanics(
      document.getElementById("exp1-gsquare-mech"),
      diag.gsquareDiagnostics
    );
  }

  /* ------------------------------------------------------------------------
     Section 4: Experiment 1b — 8-Group Fraction Sweep
     ------------------------------------------------------------------------ */
  function renderFrontierLegend() {
    const leg = document.getElementById("frontier-legend");
    if (!leg || !DATA) return;
    leg.innerHTML = (DATA.armOrder || []).map((arm) => {
      const col = armColor(arm);
      const dimmed = state.frontierHiddenArms.has(arm) ? "dimmed" : "";
      return `<span class="legend-item ${dimmed}" data-toggle-frontier-arm="${esc(arm)}">
        <span class="legend-swatch" style="background:${col}"></span>${esc(arm)}
      </span>`;
    }).join("");

    leg.querySelectorAll("[data-toggle-frontier-arm]").forEach((el) => {
      el.addEventListener("click", () => {
        const a = el.dataset.toggleFrontierArm;
        if (state.frontierHiddenArms.has(a)) state.frontierHiddenArms.delete(a);
        else state.frontierHiddenArms.add(a);
        renderFrontierAndSpeed();
      });
    });
  }

  function renderFrontierAndSpeed() {
    if (!DATA) return;
    renderFrontierLegend();
    global.GDNN_CHARTS.renderFrontierChart(
      document.getElementById("frontier-svg"),
      DATA,
      {
        mode: state.frontierMode,
        selectedTask: state.selectedGroup,
        hiddenArms: state.frontierHiddenArms,
        onSelectTask: (t) => {
          state.selectedGroup = t;
          state.selectedFraction = null;
          renderFrontierAndSpeed();
          renderGroupDeepDive();
        },
      }
    );
    global.GDNN_CHARTS.renderSpeedRatioChart(document.getElementById("speed-ratio-svg"), DATA);
  }

  function renderGroupDeepDive() {
    if (!DATA) return;
    const tasks = DATA.taskOrder || [];
    if (!tasks.length) return;
    if (!DATA.fraction[state.selectedGroup]) state.selectedGroup = tasks[0];

    // Group selector strip
    const strip = document.getElementById("group-selector-strip");
    if (strip) {
      strip.innerHTML = tasks.map((t) => {
        const tm = DATA.tasksMeta[t] || { label: t, maxIrrep: "?" };
        const active = t === state.selectedGroup ? "active" : "";
        return `
          <button class="group-pill ${active}" data-group-pick="${esc(t)}">
            <span class="g-sym">${esc(tm.label)}</span>
            <span class="g-irrep">${tm.maxIrrep ? `d=${tm.maxIrrep}×${tm.maxIrrep}` : esc(t)}</span>
          </button>
        `;
      }).join("");

      strip.querySelectorAll("[data-group-pick]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.selectedGroup = btn.dataset.groupPick;
          state.selectedFraction = null;
          renderFrontierAndSpeed();
          renderGroupDeepDive();
        });
      });
    }

    const t = state.selectedGroup;
    const tm = DATA.tasksMeta[t] || { label: t, fullName: t, desc: "" };
    const fObj = DATA.fraction[t];
    if (!fObj) return;

    const fracs = fObj.fractions || [];
    if (!state.selectedFraction || !fracs.includes(state.selectedFraction)) {
      // Default to the tightest fraction where gsquare generalizes (most dramatic contrast!)
      const gsFront = fObj.frontier?.gsquare?.majority;
      state.selectedFraction = (gsFront && fracs.includes(gsFront)) ? gsFront : fracs[fracs.length - 1];
    }

    // Group metadata + Cayley table
    const infoEl = document.getElementById("group-meta-info");
    if (infoEl) {
      infoEl.innerHTML = `
        <div style="display:flex;align-items:center;gap:0.65rem;flex-wrap:wrap;margin-bottom:0.5rem;">
          <h3 style="margin:0;font-size:1.25rem;">${esc(tm.fullName)}</h3>
          <span class="pill" style="background:rgba(34,211,238,0.14);color:#22d3ee">${esc(tm.family || "Group")}</span>
          ${tm.maxIrrep ? `<span class="pill" style="background:rgba(167,139,250,0.14);color:#a78bfa">max irrep ${tm.maxIrrep}×${tm.maxIrrep}</span>` : ""}
          ${tm.size ? `<span class="pill" style="background:rgba(148,163,184,0.12);color:#cbd5e1">|G| = ${tm.size} (${tm.pairs?.toLocaleString()} pairs)</span>` : ""}
        </div>
        <div class="math-block" style="margin:0.5rem 0 0.7rem;padding:0.55rem 0.85rem;font-size:0.84rem;">${esc(tm.operation || t)}</div>
        <p style="font-size:0.88rem;margin:0;">${esc(tm.desc || "")}</p>
      `;
    }

    global.GDNN_VISUALS.renderCayleyTable(
      document.getElementById("group-cayley-canvas"),
      document.getElementById("group-cayley-readout"),
      t
    );

    // Fraction x Arm Interactive Heatmap Table
    const heatWrap = document.getElementById("group-heatmap-wrap");
    if (heatWrap) {
      let html = `<table><thead><tr><th>Arm</th>${fracs.map((f) => {
        const isSel = f === state.selectedFraction;
        return `<th class="num" style="cursor:pointer;${isSel ? "color:#22d3ee;background:rgba(34,211,238,0.12);" : ""}" data-pick-frac="${f}">${fmtPct(f)} ${isSel ? "▼" : ""}</th>`;
      }).join("")}</tr></thead><tbody>`;

      (fObj.arms || []).forEach((arm) => {
        const col = armColor(arm);
        html += `<tr><td><span class="pill" style="background:${col}1f;color:${col}"><span class="pill-dot" style="background:${col}"></span>${esc(arm)}</span></td>`;
        fracs.forEach((f) => {
          const cell = fObj.cells?.[arm]?.[`${f}`];
          const isSel = f === state.selectedFraction;
          if (!cell) {
            html += `<td class="num" style="color:#475569;text-align:center;" data-pick-frac="${f}">—</td>`;
            return;
          }
          const rate = cell.seedsHolding / Math.max(1, cell.seedsTotal);
          let bg = "rgba(251,113,133,0.16)";
          let fg = "#fda4af";
          if (rate === 1) { bg = "rgba(52,211,153,0.22)"; fg = "#6ee7b7"; }
          else if (rate > 0.5) { bg = "rgba(34,211,238,0.20)"; fg = "#67e8f9"; }
          else if (rate > 0) { bg = "rgba(245,158,11,0.20)"; fg = "#fcd34d"; }

          let label = "";
          if (state.heatmapView === "held") {
            label = `${cell.seedsHolding}/${cell.seedsTotal}<span class="sub">${cell.heldMedianStep ? `step ${cell.heldMedianStep}` : "failed"}</span>`;
          } else if (state.heatmapView === "acc") {
            label = `${(cell.meanFinalTestAcc * 100).toFixed(1)}%<span class="sub">${cell.seedsHolding}/${cell.seedsTotal} held</span>`;
          } else {
            label = `${cell.lr}, ${cell.wd}<span class="sub">lr, wd</span>`;
          }

          const tip = `<strong>${esc(arm)}</strong> at <strong>${fmtPct(f)}</strong> train data:<br>` +
            `Seeds holding 99%: <strong>${cell.seedsHolding}/${cell.seedsTotal}</strong><br>` +
            `Median step: <strong>${cell.heldMedianStep ?? "never"}</strong><br>` +
            `Mean final test acc: <strong>${(cell.meanFinalTestAcc * 100).toFixed(2)}%</strong><br>` +
            `Selected (lr, wd): <strong>(${cell.lr}, ${cell.wd})</strong>`;

          html += `<td style="padding:4px;">
            <div class="heatmap-cell ${isSel ? "selected-col" : ""}" style="background:${bg};color:${fg};" data-pick-frac="${f}"
              data-tip-title="${esc(tm.label)} · ${esc(arm)} @ ${fmtPct(f)}" data-tip-body="${esc(tip)}">${label}</div>
          </td>`;
        });
        html += `</tr>`;
      });
      html += `</tbody></table>`;
      heatWrap.innerHTML = html;

      heatWrap.querySelectorAll("[data-pick-frac]").forEach((el) => {
        el.addEventListener("click", () => {
          state.selectedFraction = parseFloat(el.dataset.pickFrac);
          renderGroupDeepDive();
        });
      });
    }

    // Selected Fraction Curves for this group
    const curveTitle = document.getElementById("group-curve-title");
    if (curveTitle) {
      curveTitle.textContent = `${tm.label} Fresh-Seed Trajectories at ${fmtPct(state.selectedFraction)} Training Data`;
    }

    const entriesForFrac = {};
    (fObj.arms || []).forEach((arm) => {
      const c = fObj.cells?.[arm]?.[`${state.selectedFraction}`];
      if (c) entriesForFrac[arm] = c;
    });

    // Compute sensible max step so fast-converging arms aren't flattened by a 10,000-step failed arm
    const convSteps = Object.values(entriesForFrac)
      .map((c) => c.heldMaxStep || c.heldMedianStep)
      .filter(Boolean);
    const maxS = convSteps.length
      ? Math.min(10000, Math.max(1200, Math.ceil((Math.max(...convSteps) + 500) / 500) * 500))
      : 5000;

    global.GDNN_CHARTS.renderGrokkingChart(
      document.getElementById("group-curve-svg"),
      entriesForFrac,
      DATA.armsMeta,
      {
        metric: state.fracMetric,
        showSeeds: state.fracShowSeeds,
        maxStepOverride: maxS,
      }
    );
  }

  /* ------------------------------------------------------------------------
     Summary Frontier Table (mirrors results/fraction/summary.md)
     ------------------------------------------------------------------------ */
  function renderSummaryTable() {
    const wrap = document.getElementById("summary-matrix-wrap");
    if (!wrap || !DATA) return;
    const tasks = DATA.taskOrder || [];
    const arms = DATA.armOrder || [];

    let html = `<table><thead><tr><th>Arm</th>${tasks.map((t) => {
      const tm = DATA.tasksMeta[t] || { label: t };
      return `<th class="num">${esc(tm.label)}<div style="font-size:0.65rem;color:#64748b;font-weight:400;">d=${tm.maxIrrep ?? "?"}</div></th>`;
    }).join("")}</tr></thead><tbody>`;

    arms.forEach((arm) => {
      const col = armColor(arm);
      html += `<tr><td><span class="pill" style="background:${col}1f;color:${col}"><span class="pill-dot" style="background:${col}"></span>${esc(arm)}</span></td>`;
      tasks.forEach((t) => {
        const fr = DATA.fraction[t]?.frontier?.[arm];
        if (!fr) {
          html += `<td class="num" style="color:#475569">—</td>`;
          return;
        }
        if (fr.failed) {
          html += `<td class="num" style="color:#fb7185;background:rgba(251,113,133,0.08)">&gt; ${fmtPct(fr.maxTried)}</td>`;
        } else {
          // Check if this arm holds the lowest majority fraction on this group
          const bestOnTask = Math.min(
            ...arms.map((a) => {
              const f2 = DATA.fraction[t]?.frontier?.[a];
              return f2 && !f2.failed ? f2.majority : Infinity;
            })
          );
          const isBest = fr.majority === bestOnTask;
          const uniStr = fr.unanimous ? fmtPct(fr.unanimous) : "—";
          html += `<td class="num" style="${isBest ? "color:#22d3ee;font-weight:700;background:rgba(34,211,238,0.10);" : "color:#e2e8f0;"}">${fmtPct(fr.majority)} <span style="color:#7c8ea8;font-weight:400;">(${uniStr})</span></td>`;
        }
      });
      html += `</tr>`;
    });
    html += `</tbody></table>`;
    wrap.innerHTML = html;
  }

  /* ------------------------------------------------------------------------
     Navigation, Scroll Progress, Reveal & Deck Mode
     ------------------------------------------------------------------------ */
  function setupNavigationAndDeck() {
    const sections = Array.from(document.querySelectorAll(".slide-section"));
    const navLinks = Array.from(document.querySelectorAll(".nav-link"));
    const progressEl = document.getElementById("scroll-progress");
    const deckToggle = document.getElementById("deck-mode-btn");
    const deckCounter = document.getElementById("deck-counter");
    const deckPrev = document.getElementById("deck-prev");
    const deckNext = document.getElementById("deck-next");

    function jumpToSlide(idx) {
      const clamped = Math.max(0, Math.min(sections.length - 1, idx));
      state.currentSlideIdx = clamped;
      sections[clamped].scrollIntoView({ behavior: "smooth", block: "start" });
      if (deckCounter) deckCounter.textContent = `${clamped + 1} / ${sections.length}`;
    }

    function updateScrollState() {
      const scrollTop = window.scrollY;
      const docH = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      if (progressEl) progressEl.style.width = `${Math.min(100, (scrollTop / docH) * 100)}%`;

      let activeIdx = 0;
      sections.forEach((sec, idx) => {
        const top = sec.getBoundingClientRect().top;
        if (top <= window.innerHeight * 0.35) activeIdx = idx;
      });
      state.currentSlideIdx = activeIdx;
      const activeId = sections[activeIdx]?.id;
      navLinks.forEach((lnk) => {
        lnk.classList.toggle("active", lnk.getAttribute("href") === `#${activeId}`);
      });
      if (deckCounter) deckCounter.textContent = `${activeIdx + 1} / ${sections.length}`;
    }

    window.addEventListener("scroll", updateScrollState, { passive: true });
    updateScrollState();

    // Intersection observer for gentle scroll reveals
    const obs = new IntersectionObserver(
      (entries) => {
        entries.forEach((en) => {
          if (en.isIntersecting) en.target.classList.add("shown");
        });
      },
      { threshold: 0.08 }
    );
    document.querySelectorAll(".reveal").forEach((el) => obs.observe(el));

    function toggleDeck() {
      state.deckMode = !state.deckMode;
      document.body.classList.toggle("deck-mode", state.deckMode);
      if (deckToggle) {
        deckToggle.classList.toggle("btn-primary", state.deckMode);
        deckToggle.textContent = state.deckMode ? "Exit Deck Mode (P)" : "Deck Mode (P)";
      }
    }

    if (deckToggle) deckToggle.addEventListener("click", toggleDeck);
    if (deckPrev) deckPrev.addEventListener("click", () => jumpToSlide(state.currentSlideIdx - 1));
    if (deckNext) deckNext.addEventListener("click", () => jumpToSlide(state.currentSlideIdx + 1));

    document.addEventListener("keydown", (e) => {
      if (e.target.matches("input, textarea, select")) return;
      if (e.key === "p" || e.key === "P") {
        toggleDeck();
      } else if (e.key === "ArrowRight" || (state.deckMode && e.key === "ArrowDown")) {
        e.preventDefault();
        jumpToSlide(state.currentSlideIdx + 1);
      } else if (e.key === "ArrowLeft" || (state.deckMode && e.key === "ArrowUp")) {
        e.preventDefault();
        jumpToSlide(state.currentSlideIdx - 1);
      } else if (e.key === "Escape") {
        closeDataModal();
      }
    });
  }

  /* ------------------------------------------------------------------------
     Data Refresh / Live JSON Import Modal
     ------------------------------------------------------------------------ */
  function closeDataModal() {
    document.getElementById("data-modal")?.classList.remove("open");
  }

  function setupDataModal() {
    const openBtn = document.getElementById("open-data-modal");
    const closeBtn = document.getElementById("close-data-modal");
    const backdrop = document.getElementById("data-modal");
    const copyBtn = document.getElementById("copy-refresh-cmd");
    const dropzone = document.getElementById("json-dropzone");
    const fileInput = document.getElementById("json-file-input");

    if (openBtn) openBtn.addEventListener("click", () => backdrop?.classList.add("open"));
    if (closeBtn) closeBtn.addEventListener("click", closeDataModal);
    if (backdrop) backdrop.addEventListener("click", (e) => { if (e.target === backdrop) closeDataModal(); });

    if (copyBtn) {
      copyBtn.addEventListener("click", () => {
        navigator.clipboard?.writeText("python3 scripts/build_presentation.py");
        copyBtn.textContent = "Copied!";
        setTimeout(() => { copyBtn.textContent = "Copy"; }, 1600);
      });
    }

    function ingestJSONFile(file) {
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const parsed = JSON.parse(String(reader.result));
          if (!parsed.exp1 && !parsed.fraction) throw new Error("Missing exp1 / fraction keys");
          DATA = parsed;
          global.GDNN_DATA = parsed;
          renderAllDynamic();
          closeDataModal();
        } catch (err) {
          alert(`Could not load JSON: ${err.message}`);
        }
      };
      reader.readAsText(file);
    }

    if (dropzone && fileInput) {
      dropzone.addEventListener("click", () => fileInput.click());
      fileInput.addEventListener("change", () => ingestJSONFile(fileInput.files[0]));
      dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
      dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
      dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
        ingestJSONFile(e.dataTransfer.files[0]);
      });
    }
  }

  /* ------------------------------------------------------------------------
     Control Wiring & Full Render
     ------------------------------------------------------------------------ */
  function wireControls() {
    // Exp1 Metric segmented buttons
    document.querySelectorAll("[data-exp1-metric]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-exp1-metric]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.exp1Metric = btn.dataset.exp1Metric;
        renderExp1ChartOnly();
      });
    });

    const exp1SeedsToggle = document.getElementById("exp1-seeds-toggle");
    if (exp1SeedsToggle) {
      exp1SeedsToggle.addEventListener("click", () => {
        state.exp1ShowSeeds = !state.exp1ShowSeeds;
        exp1SeedsToggle.classList.toggle("active", state.exp1ShowSeeds);
        renderExp1ChartOnly();
      });
    }

    const exp1Slider = document.getElementById("exp1-step-slider");
    if (exp1Slider) {
      exp1Slider.addEventListener("input", () => {
        stopExp1Playback();
        const maxS = parseInt(exp1Slider.max, 10);
        const v = parseInt(exp1Slider.value, 10);
        state.exp1CutoffStep = v >= maxS ? null : v;
        renderExp1ChartOnly();
      });
    }

    document.getElementById("exp1-play-btn")?.addEventListener("click", toggleExp1Playback);

    // Frontier Majority vs Unanimous toggle
    document.querySelectorAll("[data-frontier-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-frontier-mode]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.frontierMode = btn.dataset.frontierMode;
        renderFrontierAndSpeed();
      });
    });

    // Heatmap view mode
    document.querySelectorAll("[data-heatmap-view]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-heatmap-view]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.heatmapView = btn.dataset.heatmapView;
        renderGroupDeepDive();
      });
    });

    // Group fraction curve metric
    document.querySelectorAll("[data-frac-metric]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-frac-metric]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.fracMetric = btn.dataset.fracMetric;
        renderGroupDeepDive();
      });
    });

    // Phase 3A spacetime task toggle
    document.querySelectorAll("[data-phase3-task]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-phase3-task]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.phase3Task = btn.dataset.phase3Task;
        global.GDNN_CHARTS.renderSpacetimeBarChart(
          document.getElementById("spacetime-bar-svg"),
          DATA,
          state.phase3Task
        );
      });
    });

    // Phase 1 / 2A table toggle
    document.querySelectorAll("[data-phase-table]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-phase-table]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.phaseTableView = btn.dataset.phaseTable;
        renderPhaseTable();
      });
    });

    // TinyStories Pareto vs Curves toggle
    document.querySelectorAll("[data-ts-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-ts-mode]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.tsChartMode = btn.dataset.tsMode;
        global.GDNN_CHARTS.renderTinyStoriesChart(
          document.getElementById("tinystories-chart-svg"),
          DATA,
          state.tsChartMode
        );
      });
    });

    // Phase 4A/4C Clifford Attention bar toggle
    document.querySelectorAll("[data-p4-attn]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-p4-attn]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.phase4AttnView = btn.dataset.p4Attn;
        global.GDNN_CHARTS.renderPhase4AttnChart(
          document.getElementById("phase4-attn-svg"),
          DATA,
          state.phase4AttnView
        );
      });
    });

    // Phase 4C TinyStories PPL vs Gate Heatmap toggle
    document.querySelectorAll("[data-p4-ts]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-p4-ts]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.phase4TsMode = btn.dataset.p4Ts;
        global.GDNN_CHARTS.renderPhase4TinyStoriesViz(
          document.getElementById("phase4-ts-svg"),
          DATA,
          state.phase4TsMode
        );
      });
    });
  }

  function renderPhaseTable() {
    const wrap = document.getElementById("phase-table-wrap");
    if (!wrap || !DATA?.phases) return;
    const p1 = DATA.phases.phase1 || {};
    const p2 = DATA.phases.phase2_scan || {};

    const fmtMS = (ms, isBest) => {
      if (!ms || ms.mean == null) return "—";
      const txt = `${(ms.mean * 100).toFixed(1)}%±${(ms.std * 100).toFixed(1)}`;
      return isBest ? `<strong style="color:var(--cyan);">${txt}</strong>` : txt;
    };

    if (state.phaseTableView === "algebra_n") {
      const alg = p1.algebra_n || { algebras: [], rows: [] };
      const bestPerCol = alg.algebras.map((_, ci) =>
        Math.max(...alg.rows.map((r) => r.values[ci]?.mean ?? -1))
      );
      let html = `<table class="data-table"><thead><tr><th>Arm (Oₕ Pose, N=2500)</th>`;
      alg.algebras.forEach((a) => { html += `<th>${esc(a)}</th>`; });
      html += `</tr></thead><tbody>`;
      alg.rows.forEach((r) => {
        html += `<tr><td><code>${esc(r.arm)}</code></td>`;
        r.values.forEach((v, ci) => {
          const isBest = v && Math.abs(v.mean - bestPerCol[ci]) < 1e-6;
          html += `<td class="mono">${fmtMS(v, isBest)}</td>`;
        });
        html += `</tr>`;
      });
      html += `</tbody></table>`;
      wrap.innerHTML = html;
      return;
    }

    const tbl = state.phaseTableView === "s5_seq" ? p1.s5_seq
      : state.phaseTableView === "scan" ? p2.simple
      : p1.oh_pose;
    if (!tbl?.rows?.length) {
      wrap.innerHTML = `<p style="color:var(--muted);font-size:0.85rem;">No table data available.</p>`;
      return;
    }

    const ns = tbl.ns || [];
    const bestPerN = {};
    ns.forEach((n) => {
      bestPerN[n] = Math.max(...tbl.rows.map((r) => r.values[String(n)]?.mean ?? -1));
    });

    const armColTitle = state.phaseTableView === "scan"
      ? "Arm (SCAN Simple Exact Match)"
      : state.phaseTableView === "s5_seq"
      ? "Arm (S₅ Seq Cl(3,0))"
      : "Arm (3D Oₕ Pose Cl(3,0))";

    let html = `<table class="data-table"><thead><tr><th>${armColTitle}</th>`;
    ns.forEach((n) => { html += `<th>N=${n}</th>`; });
    html += `<th>Time</th></tr></thead><tbody>`;
    tbl.rows.forEach((r) => {
      html += `<tr><td><code>${esc(r.arm)}</code></td>`;
      ns.forEach((n) => {
        const v = r.values[String(n)];
        const isBest = v && Math.abs(v.mean - bestPerN[n]) < 1e-6;
        html += `<td class="mono">${fmtMS(v, isBest)}</td>`;
      });
      html += `<td class="mono">${r.timeSec != null ? `${r.timeSec}s` : "—"}</td></tr>`;
    });
    html += `</tbody></table>`;
    wrap.innerHTML = html;
  }

  function renderPhasesSection() {
    if (!DATA?.phases) return;
    global.GDNN_CHARTS.renderSpacetimeBarChart(
      document.getElementById("spacetime-bar-svg"),
      DATA,
      state.phase3Task
    );
    renderPhaseTable();
    global.GDNN_CHARTS.renderTinyStoriesChart(
      document.getElementById("tinystories-chart-svg"),
      DATA,
      state.tsChartMode
    );
    global.GDNN_CHARTS.renderPhase4AttnChart(
      document.getElementById("phase4-attn-svg"),
      DATA,
      state.phase4AttnView
    );
    global.GDNN_CHARTS.renderPhase4TinyStoriesViz(
      document.getElementById("phase4-ts-svg"),
      DATA,
      state.phase4TsMode
    );
    renderPhase5Section();
  }

  let phase5View = "scale124m";
  let phase5CircuitView = "124m";

  function renderPhase5Section() {
    const p5 = DATA?.phases?.phase5;
    const p6 = DATA?.phases?.phase6;
    if (!p5 && !p6) return;

    const barSvg = document.getElementById("phase5-bar-svg");
    const g0Svg = document.getElementById("phase5-g0-svg");
    const titleEl = document.getElementById("p5-chart-title");
    const subEl = document.getElementById("p5-chart-sub");
    const g0TitleEl = document.getElementById("p5-g0-title");
    const g0SubEl = document.getElementById("p5-g0-sub");

    const armColors = {
      "diag-tok-swiglu": "#2dd4bf",
      "diag-swiglu": "#14b8a6",
      "headsplit-tok-swiglu": "#34d399",
      "sta-tok-swiglu": "#fb7185",
      "sta-swiglu": "#f43f5e",
      "std-swiglu": "#94a3b8",
      "sta-full": "#a78bfa",
      "hybrid-swiglu": "#f59e0b",
      "hybrid-tok-swiglu": "#fbbf24",
    };

    if (barSvg) {
      const W = 560, H = 285, pl = phase5View === "kernel" ? 196 : 162, pr = 82, pt = 18, pb = 28;
      let items = [];
      let fmtVal = (v) => v.toFixed(4);
      let lowerBetter = true;

      if (phase5View === "scale124m" && p6?.codemath124m?.length) {
        if (titleEl) titleEl.textContent = "Phase 6: 124M GPT-2 Small × 2.5B Tokens (3 Arms)";
        if (subEl) subEl.textContent = "Lower Val Mix Loss is better · gap shrinks 2.7× overall & 6.4× on Python Code";
        items = [...p6.codemath124m]
          .sort((a, b) => a.valMix - b.valMix)
          .map((r) => ({
            label: r.arm,
            val: r.valMix,
            color: armColors[r.arm] || "#38bdf8",
            extra: `PPL ${r.valPpl?.toFixed(2)} · code ${r.valCode?.toFixed(4)} · math ${r.valMath?.toFixed(4)} · ind ${(r.inductionAcc * 100).toFixed(1)}% · alg ${(r.mathAlgAcc * 100).toFixed(0)}%`,
            sub: `Code ${r.valCode?.toFixed(4)} · Math ${r.valMath?.toFixed(4)} · Ind ${(r.inductionAcc * 100).toFixed(1)}% · Alg ${(r.mathAlgAcc * 100).toFixed(0)}%`,
          }));
      } else if (phase5View === "codemath") {
        const cmRows = p5?.codemath50m || [];
        if (titleEl) titleEl.textContent = `Phase 5B/5C: 50M Code + Math + Prose (${cmRows.length} Arms, 500M toks)`;
        if (subEl) subEl.textContent = "Lower Val Mix Loss is better · headsplit-tok cures Shared-Q interference (#8 → #3)";
        items = [...cmRows]
          .sort((a, b) => a.valMix - b.valMix)
          .map((r) => ({ label: r.arm, val: r.valMix, color: armColors[r.arm] || "#38bdf8", extra: `code ${r.valCode?.toFixed(3)} · math ${r.valMath?.toFixed(3)}` }));
      } else if (phase5View === "fineweb") {
        if (titleEl) titleEl.textContent = "Phase 5A: FineWeb-Edu 50M (4 Arms, 500M toks)";
        if (subEl) subEl.textContent = "Lower Val Loss is better · GPT-2 BPE 50,304 vocab, ctx=1024 on Colab L4";
        items = [...(p5?.fineweb50m || [])]
          .sort((a, b) => a.valLoss - b.valLoss)
          .map((r) => ({ label: r.arm, val: r.valLoss, color: armColors[r.arm] || "#38bdf8", extra: `PPL ${r.valPpl?.toFixed(2)} · ind ${(r.inductionAcc * 100).toFixed(1)}%` }));
      } else {
        if (titleEl) titleEl.textContent = "Native M₄(ℝ) Cl(3,1) Kernel Fwd+Bwd Speedup (L4)";
        if (subEl) subEl.textContent = "Higher Speedup is better · shape=(16, 1024, 32, 16), bf16 on NVIDIA L4";
        lowerBetter = false;
        fmtVal = (v) => `${v.toFixed(2)}×`;
        items = [...(p5?.kernelBench || [])]
          .sort((a, b) => b.speedup - a.speedup)
          .map((r, i) => ({ label: r.label, val: r.speedup, color: i === 0 ? "#22d3ee" : i === 1 ? "#38bdf8" : "#64748b", extra: `${r.ms.toFixed(2)} ms` }));
      }

      if (items.length) {
        const vals = items.map((x) => x.val);
        const lo = Math.min(...vals), hi = Math.max(...vals);
        const span = Math.max(hi - lo, 1e-4);
        const rowH = (H - pt - pb) / items.length;
        const plotW = W - pl - pr;
        let svg = "";
        items.forEach((it, i) => {
          const cy = pt + i * rowH + rowH / 2;
          const bh = Math.min(phase5View === "scale124m" ? 30 : 22, rowH * 0.56);
          const frac = lowerBetter
            ? 0.35 + 0.65 * ((hi - it.val) / span)
            : Math.max(0.18, it.val / hi);
          const bw = Math.max(8, frac * plotW);
          svg += `<text x="${pl - 10}" y="${(cy + 4).toFixed(1)}" text-anchor="end" fill="#e2e8f0" font-size="11" font-family="JetBrains Mono,monospace" font-weight="${i === 0 ? 700 : 500}">${esc(it.label)}</text>`;
          svg += `<rect x="${pl}" y="${(cy - bh / 2).toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="5" fill="${it.color}" opacity="${i === 0 ? 0.96 : 0.80}"><title>${esc(it.label)}: ${fmtVal(it.val)} (${esc(it.extra)})</title></rect>`;
          svg += `<text x="${(pl + bw + 8).toFixed(1)}" y="${(cy + 4).toFixed(1)}" fill="${it.color}" font-size="11.5" font-weight="700" font-family="JetBrains Mono,monospace">${fmtVal(it.val)}</text>`;
          if (it.sub) {
            svg += `<text x="${pl}" y="${(cy + bh / 2 + 15).toFixed(1)}" fill="#94a3b8" font-size="9.5" font-family="JetBrains Mono,monospace">${esc(it.sub)}</text>`;
          }
        });
        barSvg.innerHTML = svg;
      }
    }

    if (g0Svg) {
      const sta124 = (p6?.codemath124m || []).find((a) => a.arm === "sta-tok-swiglu");
      const diag124 = (p6?.codemath124m || []).find((a) => a.arm === "diag-tok-swiglu");

      if (phase5CircuitView === "124m" && sta124?.g0ByLayerMath?.length === 12) {
        if (g0TitleEl) g0TitleEl.textContent = "124M 3-Stage Spacetime Circuit (L0 → L11)";
        if (g0SubEl) g0SubEl.textContent = "Math: G0 % (rose bars), gate g(xₜ) (cyan line), dashed = diag-tok G0 (~6%)";

        const W = 560, H = 285, pl = 44, pr = 46, pt = 34, pb = 34;
        const plotW = W - pl - pr, plotH = H - pt - pb;
        const stepX = plotW / 12;
        const xOf = (i) => pl + (i + 0.5) * stepX;
        const syG0 = (v) => pt + (1 - v / 0.90) * plotH;
        const syGate = (g) => pt + (1 - (g - 0.35) / 0.35) * plotH;

        let svg = "";
        const bands = [
          { l0: 0, l1: 5, fill: "rgba(251,113,133,0.10)", lbl: "S1: Lie Identity", col: "#fb7185" },
          { l0: 5, l1: 8, fill: "rgba(56,189,248,0.11)", lbl: "S2: Copy", col: "#38bdf8" },
          { l0: 8, l1: 12, fill: "rgba(45,212,191,0.10)", lbl: "S3: Compose", col: "#2dd4bf" },
        ];
        bands.forEach((b) => {
          const bx = pl + b.l0 * stepX, bw = (b.l1 - b.l0) * stepX;
          svg += `<rect x="${bx.toFixed(1)}" y="${pt}" width="${bw.toFixed(1)}" height="${plotH}" rx="4" fill="${b.fill}"/>`;
          svg += `<text x="${(bx + bw / 2).toFixed(1)}" y="${pt - 10}" text-anchor="middle" fill="${b.col}" font-size="10" font-weight="700" font-family="JetBrains Mono,monospace">${b.lbl}</text>`;
        });

        [0, 0.2, 0.4, 0.6, 0.8].forEach((yv) => {
          const y = syG0(yv);
          svg += `<line x1="${pl}" y1="${y.toFixed(1)}" x2="${W - pr}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.15)"/>`;
          svg += `<text x="${pl - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="#fda4af" font-size="9.5" font-family="JetBrains Mono,monospace">${Math.round(yv * 100)}%</text>`;
        });
        [0.40, 0.50, 0.60, 0.70].forEach((g) => {
          const y = syGate(g);
          svg += `<text x="${W - pr + 6}" y="${(y + 3.5).toFixed(1)}" fill="#38bdf8" font-size="9.5" font-family="JetBrains Mono,monospace">${g.toFixed(2)}</text>`;
        });

        sta124.g0ByLayerMath.forEach((v, i) => {
          const cx = xOf(i), bw = 20;
          const y = syG0(v), bh = pt + plotH - y;
          svg += `<rect x="${(cx - bw / 2).toFixed(1)}" y="${y.toFixed(1)}" width="${bw}" height="${bh.toFixed(1)}" rx="3" fill="#fb7185" opacity="0.45"><title>L${i} sta-tok G0 = ${(v * 100).toFixed(1)}%</title></rect>`;
          if (i === 0 || i === 4 || i === 11) {
            const lblY = i === 4 ? y + 14 : y - 5;
            svg += `<text x="${cx.toFixed(1)}" y="${lblY.toFixed(1)}" text-anchor="middle" fill="#fda4af" font-size="9.5" font-weight="700" font-family="JetBrains Mono,monospace">${Math.round(v * 100)}%</text>`;
          }
          svg += `<text x="${cx.toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="#cbd5e1" font-size="9.5" font-family="JetBrains Mono,monospace">L${i}</text>`;
        });

        if (diag124?.g0ByLayerMath?.length === 12) {
          const dPts = diag124.g0ByLayerMath.map((v, i) => `${xOf(i).toFixed(1)},${syG0(v).toFixed(1)}`).join(" ");
          svg += `<polyline points="${dPts}" fill="none" stroke="#2dd4bf" stroke-width="1.8" stroke-dasharray="4 3" opacity="0.85"/>`;
        }

        const gArr = sta124.gateByLayerMath || [];
        if (gArr.length === 12) {
          const gPts = gArr.map((g, i) => `${xOf(i).toFixed(1)},${syGate(g).toFixed(1)}`).join(" ");
          svg += `<polyline points="${gPts}" fill="none" stroke="#38bdf8" stroke-width="2.8" stroke-linejoin="round"/>`;
          gArr.forEach((g, i) => {
            const cx = xOf(i), cy = syGate(g);
            svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.6" fill="#38bdf8"><title>L${i} mean g(xₜ) = ${g.toFixed(3)}</title></circle>`;
            if (i === 5 || i === 11) {
              svg += `<text x="${cx.toFixed(1)}" y="${(cy - 9).toFixed(1)}" text-anchor="middle" fill="#7dd3fc" font-size="9.5" font-weight="700" font-family="JetBrains Mono,monospace">g=${g.toFixed(2)}</text>`;
            }
          });
        }
        g0Svg.innerHTML = svg;
      } else if (p5?.fineweb50m?.length) {
        if (g0TitleEl) g0TitleEl.textContent = "50M Spontaneous 10.6× Grade-0 Identity Surge (L0 → L7)";
        if (g0SubEl) g0SubEl.textContent = "Query energy in scalar identity blade G0 (isotropic random = 6.25%)";
        const W = 560, H = 285, pl = 52, pr = 118, pt = 22, pb = 38;
        const sx = (l) => pl + (l / 7) * (W - pl - pr);
        const sy = (v) => H - pb - (v / 0.72) * (H - pt - pb);
        let svg = "";
        [0, 0.2, 0.4, 0.6].forEach((yv) => {
          const y = sy(yv);
          svg += `<line x1="${pl}" y1="${y.toFixed(1)}" x2="${W - pr}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.16)"/>`;
          svg += `<text x="${pl - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="#94a3b8" font-size="10.5" font-family="JetBrains Mono,monospace">${Math.round(yv * 100)}%</text>`;
        });
        for (let l = 0; l < 8; l++) {
          svg += `<text x="${sx(l).toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="#cbd5e1" font-size="10.5" font-family="JetBrains Mono,monospace">L${l}</text>`;
        }
        const yr = sy(0.0625);
        svg += `<line x1="${pl}" y1="${yr.toFixed(1)}" x2="${W - pr}" y2="${yr.toFixed(1)}" stroke="#64748b" stroke-dasharray="4 4"/>`;
        svg += `<text x="${W - pr - 4}" y="${(yr - 5).toFixed(1)}" text-anchor="end" fill="#94a3b8" font-size="9.5">Random 6.25%</text>`;

        p5.fineweb50m.forEach((r, idx) => {
          const arr = r.g0ByLayer || [];
          if (!arr.length) return;
          const col = armColors[r.arm] || "#38bdf8";
          const pts = arr.map((v, i) => `${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
          svg += `<polyline points="${pts}" fill="none" stroke="${col}" stroke-width="${r.arm === "sta-swiglu" ? 3.2 : 2.1}" stroke-linejoin="round"/>`;
          arr.forEach((v, i) => {
            svg += `<circle cx="${sx(i).toFixed(1)}" cy="${sy(v).toFixed(1)}" r="${r.arm === "sta-swiglu" ? 4.2 : 3}" fill="${col}"/>`;
            if (r.arm === "sta-swiglu" && (i === 0 || i === 3 || i === 7)) {
              svg += `<text x="${sx(i).toFixed(1)}" y="${(sy(v) - 8).toFixed(1)}" text-anchor="middle" fill="${col}" font-size="10" font-weight="700" font-family="JetBrains Mono,monospace">${(v * 100).toFixed(0)}%</text>`;
            }
          });
          svg += `<text x="${W - pr + 10}" y="${(pt + 22 + idx * 22).toFixed(1)}" fill="${col}" font-size="11" font-weight="700" font-family="JetBrains Mono,monospace">● ${r.arm}</text>`;
        });
        g0Svg.innerHTML = svg;
      }
    }

    const p5Btns = document.querySelectorAll("#p5-view-btns [data-p5-view]");
    p5Btns.forEach((b) => {
      if (b.dataset.wired) return;
      b.dataset.wired = "1";
      b.addEventListener("click", () => {
        phase5View = b.dataset.p5View;
        p5Btns.forEach((x) => x.classList.toggle("active", x.dataset.p5View === phase5View));
        renderPhase5Section();
      });
    });

    const cBtns = document.querySelectorAll("#p5-circuit-btns [data-p5-circuit]");
    cBtns.forEach((b) => {
      if (b.dataset.wired) return;
      b.dataset.wired = "1";
      b.addEventListener("click", () => {
        phase5CircuitView = b.dataset.p5Circuit;
        cBtns.forEach((x) => x.classList.toggle("active", x.dataset.p5Circuit === phase5CircuitView));
        renderPhase5Section();
      });
    });
  }

  function renderAllDynamic() {
    renderHeaderAndKPIs();
    global.GDNN_CHARTS.renderGradePyramid(document.getElementById("grade-pyramid-svg"), DATA);
    renderArchArms();
    renderExp1Section();
    renderFrontierAndSpeed();
    renderGroupDeepDive();
    renderSummaryTable();
    renderPhasesSection();
  }

  function init() {
    setupNavigationAndDeck();
    setupDataModal();
    wireControls();

    // Start continuous mathematical animations
    global.GDNN_VISUALS.initHeroCanvas(document.getElementById("hero-canvas"));
    global.GDNN_VISUALS.initBladePlayground();
    global.GDNN_VISUALS.initMatrixKernelViz();
    global.GDNN_VISUALS.initArchitectureAnimator(
      document.getElementById("arch-canvas"),
      () => state.archArm
    );

    if (DATA) {
      renderAllDynamic();
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})(window);
