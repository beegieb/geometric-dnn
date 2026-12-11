(() => {
  "use strict";

  const DATA = window.EXPLORER_DATA;
  if (!DATA || !DATA.arms) {
    document.body.innerHTML = "<p style='padding:32px;font-family:sans-serif'>Missing explorer/data.js. Run <code>uv run python scripts/build_50m_explorer.py</code>.</p>";
    return;
  }

  const ARM_META = {
    "sta-swiglu": { name: "Spacetime Attention", short: "sta-swiglu", color: "#dc5239" },
    "diag-swiglu": { name: "1D Gate Control", short: "diag-swiglu", color: "#0f8b8d" },
    "std-swiglu": { name: "Standard GPT", short: "std-swiglu", color: "#647082" },
    "sta-full": { name: "Full Spacetime", short: "sta-full", color: "#7c4dff" },
  };
  const ARM_ORDER = ["sta-swiglu", "diag-swiglu", "std-swiglu", "sta-full"];

  const CAT_META = {
    people_roles: { label: "People & Roles", color: "#e0533c" },
    actions_present: { label: "Present Verbs", color: "#1d6fd8" },
    actions_past: { label: "Past Verbs", color: "#0e9f87" },
    scale_size: { label: "Scale & Size", color: "#d4831a" },
    polarity_logic: { label: "Polarity & Logic", color: "#7c4dff" },
    time_causality: { label: "Time & Causality", color: "#c23b85" },
    space_direction: { label: "Space & Direction", color: "#3d7a36" },
    science_tech: { label: "Science & Tech", color: "#3b4c6b" },
  };

  const state = {
    arm: "sta-swiglu",
    tab: "xray",
    sentenceId: DATA.curated_sentences[0].id,
    customTraces: null, // populated if user runs live sentence via local server
    customText: "",
    xrayLayer: 6,
    xrayHead: 4,
    selectedToken: null,
    surgeryMode: "learned",
    brainLayer: 6,
    brainHead: 4,
    surgerySliderIdx: 5, // 0..4 => 0.00..1.00, 5 => Learned
    anatomyLayer: 0,
    universeLayer: "L4_Q",
    relation: "verb_tense",
    activeCats: new Set(Object.keys(CAT_META)),
    yaw: 0.58,
    pitch: 0.34,
    zoom: 1.0,
    liveServer: false,
    cmDomain: "code",
    cmMetric: "mix",
    p6Domain: "math",
    p6SurgeryArm: "sta-tok-swiglu",
    p6Stage: "stage3_L8_11_tok_gate",
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function esc(str) {
    return String(str).replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
  }

  function gateColor(g) {
    if (g == null) return "#8d96a5";
    // Map [0.39 .. 0.50 .. 0.55] -> Blue (#1d6fd8) .. Neutral (#e9e7e0) .. Coral (#dc5239)
    if (g < 0.5) {
      const t = Math.min(1, Math.max(0, (0.5 - g) / 0.1));
      return mixHex("#f1efe9", "#1d6fd8", t);
    }
    const t = Math.min(1, Math.max(0, (g - 0.5) / 0.055));
    return mixHex("#f1efe9", "#dc5239", t);
  }

  function mixHex(a, b, t) {
    const pa = [parseInt(a.slice(1, 3), 16), parseInt(a.slice(3, 5), 16), parseInt(a.slice(5, 7), 16)];
    const pb = [parseInt(b.slice(1, 3), 16), parseInt(b.slice(3, 5), 16), parseInt(b.slice(5, 7), 16)];
    const r = Math.round(pa[0] + (pb[0] - pa[0]) * t);
    const g = Math.round(pa[1] + (pb[1] - pa[1]) * t);
    const bl = Math.round(pa[2] + (pb[2] - pa[2]) * t);
    return `rgb(${r},${g},${bl})`;
  }

  function activeTrace(arm = state.arm) {
    if (state.sentenceId === "__custom__" && state.customTraces && state.customTraces[arm]) {
      return state.customTraces[arm];
    }
    return DATA.arms[arm].sentences[state.sentenceId];
  }

  // ==================== LIVE SERVER DETECTION ====================
  async function checkLiveServer() {
    const pill = $("#live-status-pill");
    const txt = $("#live-status-text");
    const btn = $("#run-custom-btn");
    const hint = $("#custom-hint");
    try {
      const resp = await fetch("/api/health", { method: "GET" });
      if (resp.ok) {
        const info = await resp.json();
        if (info && info.ok) {
          state.liveServer = true;
          pill.classList.remove("offline");
          pill.classList.add("online");
          txt.textContent = `Live 50M (${String(info.device || "local").toUpperCase()})`;
          btn.disabled = false;
          hint.innerHTML = "Connected! Type any prompt and click <strong>Run Live</strong> to trace all 4 models in real time.";
          return;
        }
      }
    } catch (_) {
      // Standalone offline mode (file:// or static server)
    }
    state.liveServer = false;
    btn.disabled = true;
  }

  async function runCustomPrompt() {
    const input = $("#custom-prompt-input");
    const text = input.value.trim();
    if (!text || !state.liveServer) return;
    const btn = $("#run-custom-btn");
    btn.disabled = true;
    btn.textContent = "Running...";
    try {
      const resp = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      const json = await resp.json();
      if (json.traces) {
        state.customTraces = json.traces;
        state.customText = json.text;
        state.sentenceId = "__custom__";
        state.selectedToken = json.traces[state.arm].tokens.length - 1;
        renderSentencePills();
        renderXray();
      }
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Live";
    }
  }

  // ==================== TAB 1: SENTENCE X-RAY ====================
  function renderSentencePills() {
    const wrap = $("#sentence-pills");
    const items = DATA.curated_sentences.map(
      (s) =>
        `<button class="sent-pill ${state.sentenceId === s.id ? "active" : ""}" data-sid="${s.id}">${esc(s.title)}</button>`
    );
    if (state.customTraces) {
      items.unshift(
        `<button class="sent-pill ${state.sentenceId === "__custom__" ? "active" : ""}" data-sid="__custom__">Custom Live Prompt</button>`
      );
    }
    wrap.innerHTML = items.join("");
    $$(".sent-pill").forEach((b) =>
      b.addEventListener("click", () => {
        state.sentenceId = b.dataset.sid;
        const tr = activeTrace();
        state.selectedToken = tr.tokens.length - 1;
        renderSentencePills();
        renderXray();
      })
    );
  }

  function renderXrayQuickJumps() {
    const info = DATA.arms[state.arm];
    const atlas = info.circuit_atlas;
    const topInd = atlas.top_induction_heads[0];
    let bestCompose = { layer: 1, head: 2, gate: 0.52 };
    if (atlas.layers[0].gate) {
      let hi = -1;
      for (const lay of atlas.layers) {
        lay.gate.forEach((g, h) => {
          if (g > hi) {
            hi = g;
            bestCompose = { layer: lay.layer, head: h, gate: g };
          }
        });
      }
    }
    const wrap = $("#xray-quick-jumps");
    wrap.innerHTML = `
      <button class="jump-btn copy-jump" data-l="${topInd.layer}" data-h="${topInd.head}">
        Top Copy/Induction Head (L${topInd.layer}·H${topInd.head})
      </button>
      <button class="jump-btn compose-jump" data-l="${bestCompose.layer}" data-h="${bestCompose.head}">
        Top Compose Head (L${bestCompose.layer}·H${bestCompose.head})
      </button>
      <button class="jump-btn" data-l="0" data-h="0">Layer-0 Anchor (L0·H0)</button>
    `;
    wrap.querySelectorAll(".jump-btn").forEach((b) =>
      b.addEventListener("click", () => {
        state.xrayLayer = Number(b.dataset.l);
        state.xrayHead = Number(b.dataset.h);
        $("#xray-layer-slider").value = state.xrayLayer;
        $("#xray-head-slider").value = state.xrayHead;
        renderXray();
      })
    );
  }

  function renderXray() {
    const info = DATA.arms[state.arm];
    const tr = activeTrace();
    const toks = tr.tokens;
    if (state.selectedToken == null || state.selectedToken >= toks.length) {
      state.selectedToken = toks.length - 1;
    }

    // Header stats strip
    $("#xray-model-stats").innerHTML = `
      <div class="mini-stat"><span class="k">FineWeb Val Loss</span><span class="v">${info.best_val_loss.toFixed(4)}</span></div>
      <div class="mini-stat"><span class="k">Induction Copy</span><span class="v">${(info.induction_copy.acc * 100).toFixed(1)}%</span></div>
      <div class="mini-stat"><span class="k">L0 Identity G0</span><span class="v">${(info.anatomy.layers[0].q_grades[0] * 100).toFixed(1)}%</span></div>
      <div class="mini-stat"><span class="k">L7 Eff. Rank</span><span class="v">${info.anatomy.layers[7].effective_rank.toFixed(1)}</span></div>
    `;

    // Sentence description
    if (state.sentenceId === "__custom__") {
      $("#sentence-desc").textContent = `Live M4 Max trace on your prompt: "${state.customText}"`;
    } else {
      const meta = DATA.curated_sentences.find((s) => s.id === state.sentenceId);
      $("#sentence-desc").textContent = meta ? meta.description : "";
    }

    $("#xray-layer-label").textContent = `L${state.xrayLayer}`;
    $("#xray-head-label").textContent = `H${state.xrayHead}`;
    renderXrayQuickJumps();

    // Head info banner
    const layAtlas = info.circuit_atlas.layers[state.xrayLayer];
    const indScore = layAtlas.induction[state.xrayHead];
    const prevScore = layAtlas.prev_token[state.xrayHead];
    const gVal = layAtlas.gate ? layAtlas.gate[state.xrayHead] : null;
    const g0Val = info.anatomy.layers[state.xrayLayer].head_q_g0[state.xrayHead];
    let roleBadge = `<span class="tag" style="background:#eceae4;color:#4a5160">Standard SDPA Head</span>`;
    if (gVal != null) {
      if (gVal < 0.46) {
        roleBadge = `<span class="tag tag-copy">Linear Copy / Induction Head (g = ${gVal.toFixed(3)})</span>`;
      } else if (gVal > 0.505) {
        roleBadge = `<span class="tag tag-compose">Geometric Composition Head (g = ${gVal.toFixed(3)})</span>`;
      } else {
        roleBadge = `<span class="tag" style="background:#efede6;color:#404652">Balanced Hybrid Head (g = ${gVal.toFixed(3)})</span>`;
      }
    }
    $("#xray-head-banner").innerHTML = `
      <div><strong>Layer ${state.xrayLayer} · Head ${state.xrayHead}</strong> &nbsp; ${roleBadge}</div>
      <div style="display:flex;gap:14px;flex-wrap:wrap;color:#5a6270">
        <span>Induction Score: <strong>${(indScore * 100).toFixed(1)}%</strong></span>
        <span>Prev-Token Score: <strong>${(prevScore * 100).toFixed(1)}%</strong></span>
        <span>Query G0 Identity: <strong>${(g0Val * 100).toFixed(1)}%</strong></span>
      </div>
    `;

    // Attention links for selected token
    const layTrace = tr.layers[state.xrayLayer];
    const links = layTrace.attn_sparse[state.xrayHead][state.selectedToken] || [];
    const weightMap = new Map(links.map(([j, w]) => [j, w]));

    // Token strip
    const strip = $("#xray-token-strip");
    strip.innerHTML = toks
      .map((tk, i) => {
        const w = weightMap.get(i) || 0;
        const isSel = i === state.selectedToken;
        const bg = !isSel && w > 0 ? `background:rgba(${gVal != null && gVal > 0.5 ? "220,82,57" : "29,111,216"},${Math.min(0.45, w * 0.65).toFixed(2)})` : "";
        const label = tk.replace(/^\s+/, "·");
        return `<button class="tok-chip ${isSel ? "selected" : w >= 0.12 ? "attended" : ""}" style="${bg}" data-idx="${i}" title="Token ${i}: ${esc(tk)} (attn=${(w * 100).toFixed(1)}%)">${esc(label || "␣")}</button>`;
      })
      .join("");
    strip.querySelectorAll(".tok-chip").forEach((b) =>
      b.addEventListener("click", () => {
        state.selectedToken = Number(b.dataset.idx);
        renderXray();
      })
    );

    // SVG arcs
    const svg = $("#xray-arc-svg");
    const W = 1100;
    const H = 175;
    const n = toks.length;
    const xOf = (idx) => ((idx + 0.5) / n) * W;
    const xTgt = xOf(state.selectedToken);
    const arcColor = gVal != null && gVal > 0.5 ? "#dc5239" : "#1d6fd8";

    let paths = `<line x1="0" y1="${H - 12}" x2="${W}" y2="${H - 12}" stroke="#e4e1d8" stroke-width="1"/>`;
    for (const [srcIdx, w] of links) {
      if (w < 0.03) continue;
      const xSrc = xOf(srcIdx);
      const dist = Math.abs(xTgt - xSrc);
      const lift = Math.min(H - 26, Math.max(24, dist * 0.42 + 22));
      const midX = (xSrc + xTgt) / 2;
      const sw = Math.max(1.4, w * 9.5);
      const op = Math.min(0.95, 0.2 + w * 0.95);
      if (srcIdx === state.selectedToken) {
        paths += `<path d="M ${xSrc - 8} ${H - 12} C ${xSrc - 18} ${H - 52}, ${xSrc + 18} ${H - 52}, ${xSrc + 8} ${H - 12}" fill="none" stroke="${arcColor}" stroke-width="${sw.toFixed(1)}" opacity="${op.toFixed(2)}"/>`;
      } else {
        paths += `<path d="M ${xSrc.toFixed(1)} ${H - 12} Q ${midX.toFixed(1)} ${(H - 12 - lift).toFixed(1)} ${xTgt.toFixed(1)} ${H - 12}" fill="none" stroke="${arcColor}" stroke-width="${sw.toFixed(1)}" opacity="${op.toFixed(2)}" stroke-linecap="round"/>`;
      }
      if (w >= 0.12) {
        paths += `<text x="${midX.toFixed(1)}" y="${(H - 16 - lift * 0.54).toFixed(1)}" text-anchor="middle" font-size="11" font-weight="700" fill="${arcColor}">${Math.round(w * 100)}%</text>`;
      }
    }
    paths += `<circle cx="${xTgt.toFixed(1)}" cy="${H - 12}" r="5" fill="#171a21"/>`;
    svg.innerHTML = paths;

    // Next-word predictions + Gate Surgery
    const hasSurgery = tr.gate_intervention_next && Object.keys(tr.gate_intervention_next).length > 0;
    const segBtns = $$("#surgery-mode-toggle .seg-btn");
    segBtns.forEach((b) => {
      b.disabled = !hasSurgery && b.dataset.mode !== "learned";
      if (!hasSurgery && state.surgeryMode !== "learned") state.surgeryMode = "learned";
      b.classList.toggle("active", b.dataset.mode === state.surgeryMode);
    });

    const preds =
      state.surgeryMode === "learned" || !hasSurgery
        ? tr.top_next.slice(0, 6)
        : tr.gate_intervention_next[state.surgeryMode] || tr.top_next.slice(0, 6);

    const barColor =
      state.surgeryMode === "force_copy"
        ? "#1d6fd8"
        : state.surgeryMode === "force_compose"
          ? "#dc5239"
          : ARM_META[state.arm].color;

    $("#xray-pred-bars").innerHTML = preds
      .map(
        (p) => `
      <div class="pred-row">
        <span class="pred-tok">${esc(p.token.replace(/\n/g, "↵"))}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.max(2, p.prob * 100).toFixed(1)}%;background:${barColor}"></div></div>
        <span class="pred-pct">${(p.prob * 100).toFixed(1)}%</span>
      </div>`
      )
      .join("");

    // 4-model top-1 compare
    $("#xray-4model-compare").innerHTML = ARM_ORDER.map((a) => {
      const top = activeTrace(a).top_next[0];
      return `
        <div class="c4-item" style="border-left:3.5px solid ${ARM_META[a].color}">
          <span><strong>${a}</strong></span>
          <span><code>${esc(top.token)}</code> <strong>${(top.prob * 100).toFixed(0)}%</strong></span>
        </div>`;
    }).join("");

    // Selected token's 8-layer 5-grade fingerprint
    $("#selected-token-badge").textContent = `Token #${state.selectedToken}: "${toks[state.selectedToken]}"`;
    const gradeRows = tr.layers
      .map((lay) => {
        const g = lay.tok_q_grades[state.selectedToken];
        const segs = g
          .map((v, k) => `<div class="g-seg-${k}" style="width:${(v * 100).toFixed(1)}%" title="G${k}: ${(v * 100).toFixed(1)}%"></div>`)
          .join("");
        const hi = lay.layer === state.xrayLayer ? "font-weight:800;color:#171a21" : "color:#5a6270";
        return `
          <div class="g-row">
            <span style="${hi}">L${lay.layer}</span>
            <div class="g-stack">${segs}</div>
            <span style="text-align:right;font-variant-numeric:tabular-nums;color:#138a6b;font-weight:700">${(g[0] * 100).toFixed(0)}% G0</span>
          </div>`;
      })
      .join("");
    $("#xray-grade-chart").innerHTML = gradeRows;
  }

  // ==================== TAB 2: 64-HEAD BRAIN MAP ====================
  function renderBrain() {
    const info = DATA.arms[state.arm];
    const atlas = info.circuit_atlas;
    const isGated = atlas.layers[0].gate !== null;

    // 8x8 heatmap
    let html = `<div class="hm-hdr"></div>`;
    for (let h = 0; h < 8; h++) html += `<div class="hm-hdr">H${h}</div>`;

    const allPoints = [];
    for (const lay of atlas.layers) {
      html += `<div class="hm-hdr">L${lay.layer}</div>`;
      for (let h = 0; h < 8; h++) {
        const ind = lay.induction[h];
        const prev = lay.prev_token[h];
        const comm = lay.commutator[h];
        const g = isGated ? lay.gate[h] : null;
        const g0 = info.anatomy.layers[lay.layer].head_q_g0[h];
        allPoints.push({ layer: lay.layer, head: h, ind, prev, comm, g, g0 });

        const bg = isGated ? gateColor(g) : mixHex("#f1efe9", "#1d6fd8", Math.min(1, ind));
        const darkText = isGated ? g > 0.45 && g < 0.535 : ind < 0.5;
        const sel = lay.layer === state.brainLayer && h === state.brainHead ? "selected" : "";
        const ring = ind >= 0.3 ? "ind-ring" : "";
        const valText = isGated ? g.toFixed(2) : `${Math.round(ind * 100)}%`;
        html += `<button class="hm-cell ${sel} ${ring}" data-l="${lay.layer}" data-h="${h}" style="background:${bg};color:${darkText ? "#171a21" : "#fff"}" title="L${lay.layer}·H${h} | g=${g != null ? g.toFixed(3) : "—"} | ind=${(ind * 100).toFixed(1)}%">${valText}</button>`;
      }
    }
    const hm = $("#brain-heatmap");
    hm.innerHTML = html;
    hm.querySelectorAll(".hm-cell").forEach((b) =>
      b.addEventListener("click", () => {
        state.brainLayer = Number(b.dataset.l);
        state.brainHead = Number(b.dataset.h);
        renderBrain();
      })
    );

    const cur = allPoints.find((p) => p.layer === state.brainLayer && p.head === state.brainHead) || allPoints[0];
    $("#brain-head-inspector").innerHTML = `
      <strong>Selected: Layer ${cur.layer} · Head ${cur.head}</strong> (${state.arm})<br/>
      Gate <code>g_h</code>: <strong>${cur.g != null ? cur.g.toFixed(4) : "N/A (std)"}</strong> &nbsp;|&nbsp;
      Induction Score: <strong>${(cur.ind * 100).toFixed(1)}%</strong> &nbsp;|&nbsp;
      Prev-Token: <strong>${(cur.prev * 100).toFixed(1)}%</strong> &nbsp;|&nbsp;
      Query G0: <strong>${(cur.g0 * 100).toFixed(1)}%</strong>
    `;

    // Scatter plot: Gate g_h vs Induction Score
    const svg = $("#brain-scatter-svg");
    const W = 540, H = 330, padL = 56, padR = 24, padT = 26, padB = 46;
    if (!isGated) {
      svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="#5a6270" font-size="14">Standard GPT has no learnable gate g_h. Switch to sta-swiglu, diag-swiglu, or sta-full to inspect the r = -0.89 scatter.</text>`;
    } else {
      const minG = 0.40, maxG = 0.56;
      const sx = (g) => padL + ((g - minG) / (maxG - minG)) * (W - padL - padR);
      const sy = (ind) => H - padB - ind * (H - padT - padB);
      let s = "";
      // Grid
      for (const yv of [0, 0.25, 0.5, 0.75, 1.0]) {
        const y = sy(yv);
        s += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#eceae3"/>`;
        s += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#5a6270">${Math.round(yv * 100)}%</text>`;
      }
      for (const xv of [0.40, 0.44, 0.48, 0.50, 0.52, 0.56]) {
        const x = sx(xv);
        const isHalf = Math.abs(xv - 0.5) < 1e-6;
        s += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="${isHalf ? "#b5b0a2" : "#eceae3"}" ${isHalf ? 'stroke-dasharray="4 4"' : ""}/>`;
        s += `<text x="${x}" y="${H - padB + 18}" text-anchor="middle" font-size="11" fill="#5a6270">${xv.toFixed(2)}</text>`;
      }
      s += `<text x="${(padL + W - padR) / 2}" y="${H - 10}" text-anchor="middle" font-size="12" font-weight="600" fill="#171a21">Learned Head Gate g_h (← Copy | Compose →)</text>`;
      s += `<text x="16" y="${(padT + H - padB) / 2}" text-anchor="middle" font-size="12" font-weight="600" fill="#171a21" transform="rotate(-90 16 ${(padT + H - padB) / 2})">Induction Copying Score</text>`;

      // Correlation badge
      s += `<rect x="${W - 185}" y="${padT + 4}" width="155" height="28" rx="7" fill="#fdebe7" stroke="#f3c0b6"/>`;
      s += `<text x="${W - 107}" y="${padT + 22}" text-anchor="middle" font-size="12.5" font-weight="800" fill="#dc5239">Pearson r = ${atlas.corr_gate_induction.toFixed(4)}</text>`;

      const placedLabels = [];
      const sortedPts = [...allPoints].sort((a, b) => b.ind - a.ind);
      for (const p of sortedPts) {
        const cx = sx(p.g), cy = sy(p.ind);
        const isSel = p.layer === state.brainLayer && p.head === state.brainHead;
        const fill = p.ind >= 0.3 ? "#1d6fd8" : p.g > 0.5 ? "#dc5239" : "#8c94a3";
        s += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isSel ? 7.5 : p.ind >= 0.3 ? 6 : 4.5}" fill="${fill}" stroke="${isSel ? "#171a21" : "#fff"}" stroke-width="${isSel ? 2.5 : 1.2}" opacity="0.92" style="cursor:pointer" data-l="${p.layer}" data-h="${p.head}"/>`;
        if (p.ind >= 0.3) {
          let lx = cx + 9;
          let ly = cy + 3;
          // Nudge vertically if too close to an already-placed induction label
          for (const prev of placedLabels) {
            if (Math.abs(lx - prev.x) < 48 && Math.abs(ly - prev.y) < 14) {
              ly = prev.y + 15;
            }
          }
          placedLabels.push({ x: lx, y: ly });
          s += `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" font-size="10.5" font-weight="700" fill="#1d6fd8">L${p.layer}·H${p.head}</text>`;
        }
      }
      svg.innerHTML = s;
      svg.querySelectorAll("circle").forEach((c) =>
        c.addEventListener("click", () => {
          state.brainLayer = Number(c.dataset.l);
          state.brainHead = Number(c.dataset.h);
          renderBrain();
        })
      );
    }

    // Causal Surgery Lab
    const abArm = info.causal_ablations && Object.keys(info.causal_ablations).length ? state.arm : "sta-swiglu";
    const ab = DATA.arms[abArm].causal_ablations;
    const rows = [
      { key: "learned", label: "Learned Gates (Natural)", color: "#138a6b" },
      { key: "ind_heads_to_compose", label: "Override ONLY Top-5 Induction Heads → g=1", color: "#1d6fd8" },
      { key: "early_layers_to_copy", label: "Override Early Layers (L0–L3) → g=0", color: "#d4831a" },
      { key: "force_copy_all", label: "Force ALL 64 Heads → Copy (g=0)", color: "#647082" },
      { key: "force_compose_all", label: "Force ALL 64 Heads → Compose (g=1)", color: "#dc5239" },
    ];
    $("#surgery-bars-container").innerHTML = `
      <div style="font-size:12px;color:#5a6270;margin-bottom:8px">Showing causal interventions for <strong>${abArm}</strong> — Exact In-Context Induction Copying Accuracy:</div>
      <div class="pred-bars">
        ${rows
          .map((r) => {
            const m = ab[r.key];
            return `
            <div style="display:grid;grid-template-columns:235px 1fr 110px;align-items:center;gap:10px;font-size:12.5px">
              <span>${r.label}</span>
              <div class="bar-track"><div class="bar-fill" style="width:${Math.max(1.5, m.induction_acc * 100).toFixed(1)}%;background:${r.color}"></div></div>
              <span style="text-align:right;font-variant-numeric:tabular-nums"><strong>${(m.induction_acc * 100).toFixed(1)}%</strong> <span style="color:#5a6270">(PPL ${m.prose_ppl > 999 ? ">999" : m.prose_ppl.toFixed(1)})</span></span>
            </div>`;
          })
          .join("")}
      </div>
    `;

    // Global gate override slider readout
    const sliderKeys = ["0.00", "0.25", "0.50", "0.75", "1.00", "learned"];
    const skey = sliderKeys[state.surgerySliderIdx];
    $("#surgery-slider-val").textContent = skey === "learned" ? "Learned Per-Head" : `Forced g = ${skey}`;
    const curM = skey === "learned" ? ab.learned : ab.global_gate_sweep[skey];
    const explain =
      skey === "learned"
        ? "Each head uses its learned specialization: early layers compose geometrically, late induction heads copy cleanly."
        : skey === "0.50"
          ? "Forcing every head to neutral 50/50 slightly hurts copying because induction heads lose their pure-copy lane."
          : Number(skey) < 0.5
            ? "Starving the model of Clifford geometry breaks early-layer composition and collapses real prose fluency."
            : "Forcing every head toward pure geometric multiplication destroys linear copying in induction heads.";

    $("#surgery-live-readout").innerHTML = `
      <div style="font-size:13px;font-weight:700">Live Global Override Readout (${abArm})</div>
      <div class="surgery-kpi-row">
        <div class="s-kpi"><div class="label">Exact Induction Copy</div><div class="val" style="color:${curM.induction_acc > 0.7 ? "#138a6b" : "#dc5239"}">${(curM.induction_acc * 100).toFixed(1)}%</div></div>
        <div class="s-kpi"><div class="label">Science Prose PPL</div><div class="val" style="color:${curM.prose_ppl < 25 ? "#138a6b" : "#dc5239"}">${curM.prose_ppl > 999 ? curM.prose_ppl.toFixed(0) : curM.prose_ppl.toFixed(2)}</div></div>
      </div>
      <p style="margin:0;font-size:13px;color:#5a6270">${explain}</p>
    `;
  }

  // ==================== TAB 3: THE IDENTITY DISCOVERY ====================
  function renderIdentity() {
    // 1. Multi-model G0 curve across L0..L7
    const svg = $("#identity-curve-svg");
    const W = 1040, H = 270, padL = 62, padR = 30, padT = 24, padB = 42;
    const sx = (l) => padL + (l / 7) * (W - padL - padR);
    const sy = (v) => H - padB - (v / 0.75) * (H - padT - padB);

    let s = "";
    for (const yv of [0, 0.15, 0.30, 0.45, 0.60, 0.75]) {
      const y = sy(yv);
      s += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#eceae3"/>`;
      s += `<text x="${padL - 10}" y="${y + 4}" text-anchor="end" font-size="11.5" fill="#5a6270">${Math.round(yv * 100)}%</text>`;
    }
    for (let l = 0; l < 8; l++) {
      const x = sx(l);
      s += `<text x="${x}" y="${H - 14}" text-anchor="middle" font-size="12" font-weight="650" fill="#171a21">Layer ${l}</text>`;
    }
    // Random 6.25% line
    const yRand = sy(0.0625);
    s += `<line x1="${padL}" y1="${yRand}" x2="${W - padR}" y2="${yRand}" stroke="#9ca3af" stroke-dasharray="6 5" stroke-width="1.6"/>`;
    s += `<text x="${W - padR - 4}" y="${yRand - 6}" text-anchor="end" font-size="11" fill="#6b7280">Isotropic Random Baseline (1/16 = 6.25%)</text>`;

    for (const arm of ARM_ORDER) {
      const vals = DATA.arms[arm].anatomy.layers.map((l) => l.q_grades[0]);
      const pts = vals.map((v, i) => `${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
      const col = ARM_META[arm].color;
      const thick = arm === state.arm ? 3.8 : 2.2;
      const op = arm === state.arm ? 1.0 : 0.78;
      s += `<polyline points="${pts}" fill="none" stroke="${col}" stroke-width="${thick}" opacity="${op}" stroke-linejoin="round"/>`;
      vals.forEach((v, i) => {
        s += `<circle cx="${sx(i).toFixed(1)}" cy="${sy(v).toFixed(1)}" r="${arm === state.arm ? 5 : 3.5}" fill="${col}" stroke="#fff" stroke-width="1.5"/>`;
        if (arm === "sta-swiglu" && (i === 0 || i === 3 || i === 7)) {
          s += `<text x="${sx(i).toFixed(1)}" y="${(sy(v) - 10).toFixed(1)}" text-anchor="middle" font-size="11.5" font-weight="800" fill="${col}">${(v * 100).toFixed(1)}%</text>`;
        }
      });
    }
    svg.innerHTML = s;

    // 2. Interactive 5-grade anatomy bars for selected layer
    const lIdx = state.anatomyLayer;
    $("#anatomy-layer-label").textContent = `L${lIdx}`;
    const info = DATA.arms[state.arm];
    const lay = info.anatomy.layers[lIdx];
    const g0pct = (lay.q_grades[0] * 100).toFixed(1);
    const intuition =
      state.arm.startsWith("sta")
        ? lIdx <= 3
          ? `In Layer ${lIdx}, ${state.arm} puts ${g0pct}% of query energy into the scalar identity blade G0 — acting like a gentle Lie-algebra perturbation (1 + ε·twist) that mixes context without scrambling token identity.`
          : `By Layer ${lIdx}, G0 has eased down to ${g0pct}%, shifting most energy into Grade-1 spacetime vectors (${(lay.q_grades[1] * 100).toFixed(1)}%) and Grade-2 rotations & boosts (${(lay.q_grades[2] * 100).toFixed(1)}%) for rich semantic composition.`
        : `In ${state.arm}, there is no Clifford identity blade — all 5 grades stay right near the isotropic random expectation [6%, 25%, 38%, 25%, 6%].`;
    $("#anatomy-intuition-text").textContent = intuition;

    const gradeNames = [
      "G0 · Scalar Identity (1D)",
      "G1 · 4D Spacetime Vectors (4D)",
      "G2 · Rotations & Boosts (6D)",
      "G3 · 3D Trivector Volumes (4D)",
      "G4 · Pseudoscalar (1D)",
    ];
    const randBase = [0.0625, 0.25, 0.375, 0.25, 0.0625];
    const gradeCols = ["#138a6b", "#2c7be5", "#dc5239", "#d4831a", "#7c4dff"];

    $("#anatomy-grade-bars").innerHTML = `
      <div class="pred-bars">
        ${lay.q_grades
          .map(
            (v, k) => `
          <div style="display:grid;grid-template-columns:195px 1fr 122px;align-items:center;gap:10px;font-size:12.5px">
            <span>${gradeNames[k]}</span>
            <div class="bar-track" style="position:relative">
              <div class="bar-fill" style="width:${(v * 100).toFixed(1)}%;background:${gradeCols[k]}"></div>
              <div style="position:absolute;top:0;bottom:0;left:${(randBase[k] * 100).toFixed(1)}%;width:2px;background:#171a21;opacity:0.45" title="Random baseline ${(randBase[k] * 100).toFixed(1)}%"></div>
            </div>
            <span style="text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums"><strong>${(v * 100).toFixed(1)}%</strong> <span style="color:#5a6270">(rand ${(randBase[k] * 100).toFixed(0)}%)</span></span>
          </div>`
          )
          .join("")}
      </div>
      <div style="margin-top:14px;display:flex;gap:14px;flex-wrap:wrap;font-size:12.5px;color:#5a6270;background:#f3f1eb;padding:9px 12px;border-radius:9px">
        <span>Hyperbolic Boost share of G2: <strong>${(lay.q_boost_biv * 100).toFixed(1)}%</strong></span>
        <span>Timelike share of G1 vectors: <strong>${(lay.q_timelike_vec * 100).toFixed(1)}%</strong></span>
        <span>Effective Rank (L${lIdx}): <strong>${lay.effective_rank.toFixed(1)}</strong></span>
      </div>
    `;

    // 3. Linear CKA chart vs std-swiglu
    const ckaSvg = $("#cka-curve-svg");
    const cw = 520, ch = 230, cpl = 46, cpr = 18, cpt = 20, cpb = 36;
    const rows = DATA.cka_by_layer;
    const cx = (i) => cpl + (i / (rows.length - 1)) * (cw - cpl - cpr);
    const cy = (v) => ch - cpb - ((v - 0.7) / 0.32) * (ch - cpt - cpb);

    let cs = "";
    for (const yv of [0.75, 0.80, 0.85, 0.90, 0.95, 1.0]) {
      const y = cy(yv);
      cs += `<line x1="${cpl}" y1="${y}" x2="${cw - cpr}" y2="${y}" stroke="#eceae3"/>`;
      cs += `<text x="${cpl - 8}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#5a6270">${yv.toFixed(2)}</text>`;
    }
    rows.forEach((r, i) => {
      cs += `<text x="${cx(i).toFixed(1)}" y="${ch - 12}" text-anchor="middle" font-size="10.5" fill="#5a6270">${r.layer}</text>`;
    });
    const pairs = [
      { a: "std-swiglu", b: "sta-swiglu", col: "#dc5239", lbl: "std vs sta-swiglu" },
      { a: "std-swiglu", b: "diag-swiglu", col: "#0f8b8d", lbl: "std vs diag-swiglu" },
      { a: "std-swiglu", b: "sta-full", col: "#7c4dff", lbl: "std vs sta-full" },
    ];
    for (const pr of pairs) {
      const pts = rows.map((r, i) => `${cx(i).toFixed(1)},${cy(r.matrix[pr.a][pr.b]).toFixed(1)}`).join(" ");
      cs += `<polyline points="${pts}" fill="none" stroke="${pr.col}" stroke-width="2.6"/>`;
    }
    ckaSvg.innerHTML = cs;

    $("#rank-comparison-strip").innerHTML = ARM_ORDER.map((a) => {
      const r7 = DATA.arms[a].anatomy.layers[7].effective_rank;
      const isBest = a === "sta-swiglu";
      return `
        <div class="mini-stat" style="${isBest ? "border-color:#9be0cd;background:#e4f6f0" : ""}">
          <span class="k">${a}</span>
          <span class="v">${r7.toFixed(1)}${isBest ? " ★" : ""}</span>
        </div>`;
    }).join("");
  }

  // ==================== TAB 4: 3D CONCEPT UNIVERSE ====================
  let projectedPoints = [];

  function renderCategoryFilters() {
    const wrap = $("#cat-filters");
    wrap.innerHTML = Object.entries(CAT_META)
      .map(
        ([k, m]) => `
        <button class="cat-chip ${state.activeCats.has(k) ? "on" : ""}" data-cat="${k}">
          <span class="dot" style="background:${m.color}"></span>${m.label}
        </button>`
      )
      .join("");
    wrap.querySelectorAll(".cat-chip").forEach((b) =>
      b.addEventListener("click", () => {
        const c = b.dataset.cat;
        if (state.activeCats.has(c)) state.activeCats.delete(c);
        else state.activeCats.add(c);
        renderCategoryFilters();
        drawUniverse3D();
        renderLightCone();
      })
    );
  }

  function project3D(xyz, w, h) {
    const [x, y, z] = xyz;
    const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
    const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
    const x1 = x * cy - z * sy;
    const z1 = x * sy + z * cy;
    const y2 = y * cp - z1 * sp;
    const z2 = y * sp + z1 * cp;
    const persp = (2.7 / (2.7 - z2)) * state.zoom;
    const scale = Math.min(w, h) * 0.37;
    return { sx: w / 2 + x1 * scale * persp, sy: h / 2 - y2 * scale * persp, depth: z2, scale: persp };
  }

  function drawUniverse3D() {
    const canvas = $("#universe-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(320, rect.width || 720);
    const h = Math.max(320, rect.height || 440);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    // Subtle 3D axes
    const origin = project3D([0, 0, 0], w, h);
    const axes = [
      { v: [0.95, 0, 0], lbl: "PC1" },
      { v: [0, 0.95, 0], lbl: "PC2" },
      { v: [0, 0, 0.95], lbl: "PC3" },
    ];
    ctx.strokeStyle = "#dfd9cc";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#8a8f9a";
    ctx.font = "11px sans-serif";
    for (const ax of axes) {
      const p = project3D(ax.v, w, h);
      ctx.beginPath();
      ctx.moveTo(origin.sx, origin.sy);
      ctx.lineTo(p.sx, p.sy);
      ctx.stroke();
      ctx.fillText(ax.lbl, p.sx + 4, p.sy + 3);
    }

    const layerData = DATA.arms[state.arm].constellation[state.universeLayer];

    // Optional relation arrows
    if (state.relation !== "none" && layerData.relations[state.relation]) {
      const pairs = layerData.relations[state.relation].pairs;
      for (const pr of pairs) {
        const pa = project3D(pr.a_xyz, w, h);
        const pb = project3D(pr.b_xyz, w, h);
        ctx.strokeStyle = "rgba(220, 82, 57, 0.65)";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(pa.sx, pa.sy);
        ctx.lineTo(pb.sx, pb.sy);
        ctx.stroke();

        // Arrowhead
        const ang = Math.atan2(pb.sy - pa.sy, pb.sx - pa.sx);
        ctx.fillStyle = "#dc5239";
        ctx.beginPath();
        ctx.moveTo(pb.sx, pb.sy);
        ctx.lineTo(pb.sx - 8 * Math.cos(ang - 0.4), pb.sy - 8 * Math.sin(ang - 0.4));
        ctx.lineTo(pb.sx - 8 * Math.cos(ang + 0.4), pb.sy - 8 * Math.sin(ang + 0.4));
        ctx.closePath();
        ctx.fill();
      }
    }

    // Words sorted back-to-front
    projectedPoints = layerData.words
      .filter((wd) => state.activeCats.has(wd.category))
      .map((wd) => ({ wd, p: project3D(wd.xyz, w, h) }))
      .sort((a, b) => a.p.depth - b.p.depth);

    // Priority words (relation endpoints always labeled first) + non-overlapping screen-space label placement
    const relWords = new Set();
    if (state.relation !== "none" && layerData.relations[state.relation]) {
      for (const pr of layerData.relations[state.relation].pairs) {
        relWords.add(pr.a);
        relWords.add(pr.b);
      }
    }
    const labelBoxes = [];
    const canPlaceLabel = (x, y, textW) => {
      for (const b of labelBoxes) {
        if (x < b.x + b.w + 4 && x + textW + 4 > b.x && Math.abs(y - b.y) < 13) return false;
      }
      labelBoxes.push({ x, y, w: textW });
      return true;
    };

    for (const { wd, p } of projectedPoints) {
      const col = (CAT_META[wd.category] && CAT_META[wd.category].color) || "#5a6270";
      const isRel = relWords.has(wd.word);
      const r = Math.max(3.8, (isRel ? 6.0 : 4.8) * p.scale);
      const alpha = Math.min(1, Math.max(0.38, (isRel ? 0.95 : 0.62) + p.depth * 0.35));
      ctx.globalAlpha = alpha;
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(p.sx, p.sy, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = isRel ? "#171a21" : "#fff";
      ctx.lineWidth = isRel ? 1.6 : 1.2;
      ctx.stroke();

      ctx.font = `${isRel || p.depth > 0.1 ? "600 " : ""}11.5px -apple-system, sans-serif`;
      const lx = p.sx + r + 4;
      const ly = p.sy + 4;
      const tw = ctx.measureText(wd.word).width;
      if (isRel || canPlaceLabel(lx, ly, tw)) {
        if (isRel) labelBoxes.push({ x: lx, y: ly, w: tw });
        ctx.fillStyle = "#171a21";
        ctx.fillText(wd.word, lx, ly);
      }
    }
    ctx.globalAlpha = 1;
  }

  function renderAnalogyBreakdown() {
    const wrap = $("#analogy-subspace-bars");
    const layerData = DATA.arms[state.arm].constellation[state.universeLayer];
    const relKey = state.relation === "none" ? "verb_tense" : state.relation;
    const rel = layerData.relations[relKey];
    if (!rel) return;

    const subs = [
      { k: "full", label: "Full 16D Multivector", col: "#171a21" },
      { k: "G0_scalar", label: "G0 · Scalar Identity", col: "#138a6b" },
      { k: "G1_vec4", label: "G1 · 4D Spacetime Vector", col: "#2c7be5" },
      { k: "G2_rot", label: "G2 · Spatial Rotations", col: "#dc5239" },
      { k: "G2_boost", label: "G2 · Hyperbolic Boosts", col: "#d4831a" },
    ];
    wrap.innerHTML = `
      <div style="font-size:12px;color:#5a6270;margin-bottom:8px">
        Relation: <strong>${relKey}</strong> (${state.arm}, ${state.universeLayer}) · Pair-diff G0 share: <strong>${(rel.diff_grades[0] * 100).toFixed(1)}%</strong>
      </div>
      <div class="pred-bars">
        ${subs
          .map((sb) => {
            const v = rel.subspace_cos[sb.k];
            const pct = Math.max(2, Math.min(100, Math.abs(v) * 140));
            return `
            <div style="display:grid;grid-template-columns:155px 1fr 56px;align-items:center;gap:8px;font-size:12px">
              <span>${sb.label}</span>
              <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${v >= 0 ? sb.col : "#b0b7c3"}"></div></div>
              <span style="text-align:right;font-weight:700;font-variant-numeric:tabular-nums">${v >= 0 ? "+" : ""}${v.toFixed(3)}</span>
            </div>`;
          })
          .join("")}
      </div>
    `;
  }

  function renderLightCone() {
    const svg = $("#lightcone-svg");
    const layerData = DATA.arms[state.arm].constellation[state.universeLayer];
    const words = layerData.words.filter((wd) => state.activeCats.has(wd.category));
    const W = 420, H = 245, pl = 44, pr = 18, pt = 18, pb = 34;

    const maxR = Math.max(0.5, ...words.map((w) => w.r_space)) * 1.12;
    const maxT = Math.max(0.5, ...words.map((w) => w.t_abs)) * 1.12;
    const lim = Math.max(maxR, maxT);
    const sx = (r) => pl + (r / lim) * (W - pl - pr);
    const sy = (t) => H - pb - (t / lim) * (H - pt - pb);

    let s = "";
    // 45-degree light cone line (r == |t|)
    s += `<polygon points="${pl},${H - pb} ${pl},${pt} ${sx(lim)},${sy(lim)}" fill="rgba(220,82,57,0.06)"/>`;
    s += `<line x1="${pl}" y1="${H - pb}" x2="${sx(lim)}" y2="${sy(lim)}" stroke="#dc5239" stroke-dasharray="5 4" stroke-width="1.4"/>`;
    s += `<text x="${pl + 8}" y="${pt + 14}" font-size="10.5" font-weight="700" fill="#dc5239">Timelike (|e₄| &gt; r)</text>`;
    s += `<text x="${W - pr - 4}" y="${H - pb - 8}" text-anchor="end" font-size="10.5" font-weight="700" fill="#1d6fd8">Spacelike (r &gt; |e₄|)</text>`;
    s += `<line x1="${pl}" y1="${H - pb}" x2="${W - pr}" y2="${H - pb}" stroke="#d5d1c6"/>`;
    s += `<line x1="${pl}" y1="${pt}" x2="${pl}" y2="${H - pb}" stroke="#d5d1c6"/>`;
    s += `<text x="${(pl + W - pr) / 2}" y="${H - 8}" text-anchor="middle" font-size="11" fill="#5a6270">Spatial Radius r = ‖(e₁,e₂,e₃)‖</text>`;
    s += `<text x="14" y="${(pt + H - pb) / 2}" text-anchor="middle" font-size="11" fill="#5a6270" transform="rotate(-90 14 ${(pt + H - pb) / 2})">Time |e₄|</text>`;

    for (const wd of words) {
      const col = (CAT_META[wd.category] && CAT_META[wd.category].color) || "#5a6270";
      s += `<circle cx="${sx(wd.r_space).toFixed(1)}" cy="${sy(wd.t_abs).toFixed(1)}" r="4" fill="${col}" opacity="0.85"><title>${esc(wd.word)} (${wd.category}) r=${wd.r_space.toFixed(2)} |t|=${wd.t_abs.toFixed(2)}</title></circle>`;
    }
    svg.innerHTML = s;
  }

  function renderUniverse() {
    renderCategoryFilters();
    drawUniverse3D();
    renderAnalogyBreakdown();
    renderLightCone();
  }

  // ==================== TAB 5: HONEST SCORECARD ====================
  function renderScorecard() {
    // Loss curve SVG
    const svg = $("#loss-curve-svg");
    const W = 1040, H = 280, pl = 60, pr = 175, pt = 22, pb = 40;
    const minL = 3.65, maxL = 5.95;
    const sx = (tok) => pl + (tok / 500_000_000) * (W - pl - pr);
    const sy = (loss) => H - pb - ((loss - minL) / (maxL - minL)) * (H - pt - pb);

    let s = "";
    for (const lv of [3.7, 4.0, 4.5, 5.0, 5.5]) {
      const y = sy(lv);
      s += `<line x1="${pl}" y1="${y}" x2="${W - pr}" y2="${y}" stroke="#eceae3"/>`;
      s += `<text x="${pl - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#5a6270">${lv.toFixed(1)}</text>`;
    }
    for (const tm of [100, 200, 300, 400, 500]) {
      const x = sx(tm * 1e6);
      s += `<line x1="${x}" y1="${pt}" x2="${x}" y2="${H - pb}" stroke="#f1efe9"/>`;
      s += `<text x="${x}" y="${H - 14}" text-anchor="middle" font-size="11" fill="#5a6270">${tm}M tok</text>`;
    }
    ARM_ORDER.forEach((arm, idx) => {
      const tr = DATA.arms[arm].training;
      if (!tr || !tr.curve) return;
      const entries = Object.entries(tr.curve)
        .map(([k, v]) => [Number(k), Number(v)])
        .sort((a, b) => a[0] - b[0]);
      const pts = entries.map(([t, l]) => `${sx(t).toFixed(1)},${sy(l).toFixed(1)}`).join(" ");
      const col = ARM_META[arm].color;
      s += `<polyline points="${pts}" fill="none" stroke="${col}" stroke-width="${arm === state.arm ? 3.5 : 2.3}" stroke-linejoin="round"/>`;
      const last = entries[entries.length - 1];
      const ly = sy(last[1]) + (idx - 1.5) * 4;
      s += `<circle cx="${sx(last[0]).toFixed(1)}" cy="${sy(last[1]).toFixed(1)}" r="4" fill="${col}"/>`;
      s += `<text x="${W - pr + 10}" y="${(pt + 22 + idx * 24).toFixed(1)}" font-size="12" font-weight="700" fill="${col}">● ${arm}: ${last[1].toFixed(4)}</text>`;
    });
    svg.innerHTML = s;

    // Full comparison table
    const metrics = ARM_ORDER.map((arm) => {
      const r = DATA.arms[arm];
      const tr = r.training || {};
      const prosePpl = r.causal_ablations && r.causal_ablations.learned ? r.causal_ablations.learned.prose_ppl : null;
      return {
        arm,
        valLoss: tr.best_val_loss != null ? tr.best_val_loss : r.best_val_loss,
        valPpl: tr.best_val_ppl || Math.exp(r.best_val_loss),
        prosePpl,
        indAcc: r.induction_copy.acc * 100,
        hsNorm: r.hellaswag ? r.hellaswag.acc_norm * 100 : null,
        rank7: r.anatomy.layers[7].effective_rank,
        tenseCos: r.constellation.L4_Q.relations.verb_tense.subspace_cos.full,
        corrInd: r.circuit_atlas.corr_gate_induction,
        tokS: tr.tok_per_s || 0,
      };
    });

    const bestLoss = Math.min(...metrics.map((m) => m.valLoss));
    const bestInd = Math.max(...metrics.map((m) => m.indAcc));
    const bestRank = Math.max(...metrics.map((m) => m.rank7));
    const bestTense = Math.max(...metrics.map((m) => m.tenseCos));
    const bestProse = Math.min(...metrics.filter((m) => m.prosePpl != null).map((m) => m.prosePpl));

    $("#scorecard-table-wrap").innerHTML = `
      <table class="score-table">
        <thead>
          <tr>
            <th>Model (51.46M params)</th>
            <th>FineWeb Val Loss</th>
            <th>Val PPL</th>
            <th>Science Prose PPL</th>
            <th>Induction Copy</th>
            <th>HellaSwag (2K)</th>
            <th>L4 Tense Analogy</th>
            <th>L7 Eff. Rank</th>
            <th>Corr(g_h, Ind)</th>
            <th>L4 Tok/s</th>
          </tr>
        </thead>
        <tbody>
          ${metrics
            .map(
              (m) => `
            <tr>
              <td><span class="dot" style="background:${ARM_META[m.arm].color};margin-right:7px"></span><strong>${m.arm}</strong></td>
              <td class="${m.valLoss === bestLoss ? "best-cell" : ""}">${m.valLoss.toFixed(4)}</td>
              <td class="${m.valLoss === bestLoss ? "best-cell" : ""}">${m.valPpl.toFixed(2)}</td>
              <td class="${m.prosePpl === bestProse ? "best-cell" : ""}">${m.prosePpl != null ? m.prosePpl.toFixed(2) : "—"}</td>
              <td class="${m.indAcc === bestInd ? "best-cell" : ""}">${m.indAcc.toFixed(1)}%</td>
              <td>${m.hsNorm != null ? m.hsNorm.toFixed(2) + "%" : "—"}</td>
              <td class="${m.tenseCos === bestTense ? "best-cell" : ""}">+${m.tenseCos.toFixed(3)}</td>
              <td class="${m.rank7 === bestRank ? "best-cell" : ""}">${m.rank7.toFixed(1)}</td>
              <td>${m.corrInd != null ? m.corrInd.toFixed(4) : "—"}</td>
              <td>${m.tokS ? m.tokS.toLocaleString("en-US", { maximumFractionDigits: 0 }) : "—"}</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>
    `;
  }

  // ==================== TAB 6: CODE + MATH LAB ====================
  const CM_ARMS_ORDER = [
    "diag-tok-swiglu",
    "diag-swiglu",
    "headsplit-tok-swiglu",
    "sta-tok-swiglu",
    "sta-swiglu",
    "std-swiglu",
    "hybrid-swiglu",
    "hybrid-tok-swiglu",
  ];
  const CM_COLORS = {
    "diag-tok-swiglu": "#0c7475",
    "diag-swiglu": "#16a3a5",
    "headsplit-tok-swiglu": "#10b981",
    "sta-tok-swiglu": "#c93b25",
    "sta-swiglu": "#e3644d",
    "std-swiglu": "#647082",
    "hybrid-swiglu": "#8e63d6",
    "hybrid-tok-swiglu": "#a985e6",
  };

  function renderCodeMath() {
    const cm = DATA.codemath;
    if (!cm) return;

    // 1. Token-by-Token g(x_t) Heatmap Strip
    const strip = cm.tok_gate_strips && cm.tok_gate_strips[state.cmDomain];
    const box = $("#cm-token-heatmap");
    if (strip) {
      const vals = strip.g_l4_7;
      box.innerHTML = strip.tokens
        .map((tk, i) => {
          const g = vals[i];
          const bg = gateColor(g);
          const isDark = g < 0.435 || g > 0.545;
          const display = tk === "\n" ? "↵\n" : tk;
          return `<span class="hm-tok" style="background:${bg};color:${isDark ? "#fff" : "#171a21"}" title="Token ${i}: ${esc(JSON.stringify(tk))} | L4–L7 g(x) = ${g.toFixed(3)} | L4 g(x) = ${strip.g_l4[i].toFixed(3)}">${esc(display)}</span>`;
        })
        .join("");
      const minG = Math.min(...vals), maxG = Math.max(...vals);
      const meanG = vals.reduce((a, b) => a + b, 0) / vals.length;
      $("#cm-tok-stats").innerHTML =
        `Domain <strong>${state.cmDomain}</strong> · L4–L7 per-token <code>g(x<sub>t</sub>)</code> range: <strong>${minG.toFixed(3)}</strong> (deepest Copy) → <strong>${maxG.toFixed(3)}</strong> (strongest Clifford Compose), mean <strong>${meanG.toFixed(3)}</strong>.`;
    }

    // 2. 7-Arm Leaderboard Bars
    const rows = CM_ARMS_ORDER.filter((a) => cm.arms[a]).map((arm) => {
      const info = cm.arms[arm];
      const run = cm.runs[arm] || {};
      const dom = run.best_domain_val_loss || {};
      return {
        arm,
        mix: run.best_val_loss,
        code: dom.code,
        math: dom.math,
        prose: dom.prose,
        ind: info.induction_copy.acc * 100,
        pySyn: info.code_math_probes.python_syntax_logic.mean_margin,
        pyVar: info.code_math_probes.python_var_tracking.mean_margin,
        mathAcc: info.code_math_probes.math_arithmetic_algebra.acc * 100,
        tokS: run.tok_per_s || 0,
      };
    });
    const mKey = state.cmMetric;
    const isHigherBetter = mKey === "ind";
    const sorted = [...rows].sort((a, b) => (isHigherBetter ? b[mKey] - a[mKey] : a[mKey] - b[mKey]));
    const valsM = sorted.map((r) => r[mKey]);
    const lo = Math.min(...valsM), hi = Math.max(...valsM);
    const span = Math.max(hi - lo, 1e-4);

    $("#cm-leaderboard-bars").innerHTML = sorted
      .map((r, i) => {
        const v = r[mKey];
        // For loss metrics, show longer bar = better (inverted relative to worst + margin)
        const frac = isHigherBetter ? 0.3 + 0.7 * ((v - lo) / span) : 0.3 + 0.7 * ((hi - v) / span);
        const fmt = mKey === "ind" ? `${v.toFixed(1)}%` : v.toFixed(4);
        return `
          <div style="display:grid;grid-template-columns:150px 1fr 70px;align-items:center;gap:10px;font-size:12.5px">
            <span><strong>#${i + 1}</strong> <code>${r.arm}</code></span>
            <div class="bar-track"><div class="bar-fill" style="width:${(frac * 100).toFixed(1)}%;background:${CM_COLORS[r.arm]}"></div></div>
            <span style="text-align:right;font-weight:${i === 0 ? 800 : 650};font-variant-numeric:tabular-nums">${fmt}</span>
          </div>`;
      })
      .join("");

    // 3. Domain-Stratified G0 & Shared-Q Interference SVG
    const svg = $("#cm-g0-svg");
    const W = 540, H = 265, pl = 44, pr = 14, pt = 22, pb = 62;
    const gArms = ["headsplit-tok-swiglu", "sta-swiglu", "sta-tok-swiglu", "hybrid-swiglu", "hybrid-tok-swiglu", "diag-tok-swiglu", "std-swiglu"].filter((a) => cm.arms[a]);
    const doms = [
      { k: "code", col: "#1d6fd8", lbl: "Code" },
      { k: "math", col: "#d4831a", lbl: "Math" },
      { k: "prose", col: "#138a6b", lbl: "Prose" },
    ];
    const maxY = 0.44;
    const sy = (v) => H - pb - (v / maxY) * (H - pt - pb);
    const groupW = (W - pl - pr) / gArms.length;

    let s = "";
    for (const yv of [0, 0.1, 0.2, 0.3, 0.4]) {
      const y = sy(yv);
      s += `<line x1="${pl}" y1="${y}" x2="${W - pr}" y2="${y}" stroke="#eceae3"/>`;
      s += `<text x="${pl - 6}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#5a6270">${Math.round(yv * 100)}%</text>`;
    }
    const yRand = sy(0.0625);
    s += `<line x1="${pl}" y1="${yRand}" x2="${W - pr}" y2="${yRand}" stroke="#9ca3af" stroke-dasharray="4 4"/>`;

    // Legend
    doms.forEach((d, i) => {
      const lx = W - 185 + i * 58;
      s += `<rect x="${lx}" y="6" width="9" height="9" rx="2" fill="${d.col}"/>`;
      s += `<text x="${lx + 13}" y="14" font-size="10.5" font-weight="650" fill="#5a6270">${d.lbl}</text>`;
    });

    gArms.forEach((arm, gi) => {
      const gx = pl + gi * groupW + 8;
      const bw = Math.max(8, (groupW - 20) / 3);
      doms.forEach((d, di) => {
        const v = cm.arms[arm].domain_geometry[d.k].mean_g0;
        const y = sy(v);
        const bh = H - pb - y;
        s += `<rect x="${(gx + di * (bw + 2)).toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${d.col}" opacity="0.9"><title>${arm} (${d.lbl}): mean G0 = ${(v * 100).toFixed(1)}%</title></rect>`;
      });
      const shortLbl = arm.replace("-swiglu", "").replace("headsplit-tok", "split(STA)");
      s += `<text x="${(gx + bw * 1.5 + 2).toFixed(1)}" y="${H - pb + 16}" text-anchor="middle" font-size="9.5" font-weight="650" fill="#171a21">${shortLbl}</text>`;
    });
    // Bracket highlighting shared-Q interference (indices 3 & 4 when headsplit is index 0)
    const hStart = gArms.indexOf("hybrid-swiglu");
    if (hStart >= 0) {
      const hx1 = pl + hStart * groupW + 4, hx2 = pl + (hStart + 2) * groupW - 6;
      s += `<line x1="${hx1}" y1="${H - 28}" x2="${hx2}" y2="${H - 28}" stroke="#dc5239" stroke-width="1.5"/>`;
      s += `<text x="${(hx1 + hx2) / 2}" y="${H - 13}" text-anchor="middle" font-size="10" font-weight="700" fill="#dc5239">Shared-Q Interference (G0 crushed 2×)</text>`;
    }
    svg.innerHTML = s;

    // 4. Full 7-Arm Table
    const bestMix = Math.min(...rows.map((r) => r.mix));
    const bestCode = Math.min(...rows.map((r) => r.code));
    const bestMath = Math.min(...rows.map((r) => r.math));
    const bestProse = Math.min(...rows.map((r) => r.prose));
    const bestInd = Math.max(...rows.map((r) => r.ind));
    const bestSyn = Math.max(...rows.map((r) => r.pySyn));
    const bestVar = Math.max(...rows.map((r) => r.pyVar));

    $("#cm-full-table").innerHTML = `
      <table class="score-table">
        <thead>
          <tr>
            <th>Arm (50M × 500M)</th>
            <th>Val Mix</th>
            <th>Val Code</th>
            <th>Val Math</th>
            <th>Val Prose</th>
            <th>Induction Copy</th>
            <th>Py Syntax Margin</th>
            <th>Py Var Margin</th>
            <th>L4 Tok/s</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .map(
              (r) => `
            <tr>
              <td><span class="dot" style="background:${CM_COLORS[r.arm]};margin-right:7px"></span><strong>${r.arm}</strong></td>
              <td class="${r.mix === bestMix ? "best-cell" : ""}">${r.mix.toFixed(4)}</td>
              <td class="${r.code === bestCode ? "best-cell" : ""}">${r.code.toFixed(4)}</td>
              <td class="${r.math === bestMath ? "best-cell" : ""}">${r.math.toFixed(4)}</td>
              <td class="${r.prose === bestProse ? "best-cell" : ""}">${r.prose.toFixed(4)}</td>
              <td class="${r.ind === bestInd ? "best-cell" : ""}">${r.ind.toFixed(1)}%</td>
              <td class="${r.pySyn === bestSyn ? "best-cell" : ""}">${r.pySyn >= 0 ? "+" : ""}${r.pySyn.toFixed(2)}</td>
              <td class="${r.pyVar === bestVar ? "best-cell" : ""}">${r.pyVar >= 0 ? "+" : ""}${r.pyVar.toFixed(2)}</td>
              <td>${r.tokS.toLocaleString("en-US", { maximumFractionDigits: 0 })}</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>
    `;
  }

  // ==================== TAB 7: 124M GPT-2 SMALL SCALE-UP ====================
  function renderScale124m() {
    const p6 = DATA.phase6_124m;
    if (!p6 || !p6.deep) return;

    // 1. 12-Layer 3-Stage Spacetime Circuit SVG (G0 bars + mean g(x_t) line + stage shading)
    const svg = $("#p6-circuit-svg");
    const tr = p6.deep["sta-tok-swiglu"].domain_traces[state.p6Domain];
    const diagTr = p6.deep["diag-tok-swiglu"].domain_traces[state.p6Domain];
    const W = 1040, H = 296, pl = 56, pr = 58, pt = 34, pb = 54;
    const plotW = W - pl - pr, plotH = H - pt - pb;
    const nL = 12;
    const stepX = plotW / nL;
    const xOf = (i) => pl + (i + 0.5) * stepX;
    const syG0 = (v) => pt + (1 - v / 0.90) * plotH;
    const syGate = (v) => pt + (1 - (v - 0.35) / 0.35) * plotH; // 0.35..0.70

    let s = "";
    // Stage background bands
    const bands = [
      { l0: 0, l1: 5, fill: "rgba(220,82,57,0.06)", lbl: "STAGE 1 (L0–L4): Near-Identity Lie Perturbations", col: "#b53f2a" },
      { l0: 5, l1: 8, fill: "rgba(29,111,216,0.07)", lbl: "STAGE 2 (L5–L7): Copy Bottleneck", col: "#1d6fd8" },
      { l0: 8, l1: 12, fill: "rgba(19,138,107,0.07)", lbl: "STAGE 3 (L8–L11): Clifford Compose Surge", col: "#0f7a5d" },
    ];
    bands.forEach((b) => {
      const bx = pl + b.l0 * stepX, bw = (b.l1 - b.l0) * stepX;
      s += `<rect x="${bx.toFixed(1)}" y="${pt}" width="${bw.toFixed(1)}" height="${plotH}" fill="${b.fill}" rx="6"/>`;
      s += `<text x="${(bx + bw / 2).toFixed(1)}" y="${pt - 10}" text-anchor="middle" font-size="11" font-weight="750" fill="${b.col}">${b.lbl}</text>`;
    });

    // Left axis (G0 %)
    for (const v of [0, 0.2, 0.4, 0.6, 0.8]) {
      const y = syG0(v);
      s += `<line x1="${pl}" y1="${y}" x2="${W - pr}" y2="${y}" stroke="#e7e5de"/>`;
      s += `<text x="${pl - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#b53f2a">${Math.round(v * 100)}%</text>`;
    }
    s += `<text x="14" y="${pt + plotH / 2}" transform="rotate(-90 14 ${pt + plotH / 2})" text-anchor="middle" font-size="11" font-weight="700" fill="#b53f2a">Query G0 Scalar %</text>`;

    // Right axis (Gate g(x_t))
    for (const g of [0.40, 0.50, 0.60, 0.70]) {
      const y = syGate(g);
      s += `<text x="${W - pr + 8}" y="${y + 4}" font-size="11" fill="#1d6fd8">${g.toFixed(2)}</text>`;
    }
    s += `<text x="${W - 14}" y="${pt + plotH / 2}" transform="rotate(90 ${W - 14} ${pt + plotH / 2})" text-anchor="middle" font-size="11" font-weight="700" fill="#1d6fd8">Mean Token Gate g(x)</text>`;

    // G0 bars (sta-tok) & diag-tok flat reference line — G0% readouts live cleanly below L0..L11 axis so zero line overlap!
    const g0Arr = tr.grades_by_layer.map((row) => row[0]);
    const diagG0 = diagTr.grades_by_layer.map((row) => row[0]);
    const gateArr = tr.layer_mean_gate;
    s += `<text x="${pl - 8}" y="${H - 18}" text-anchor="end" font-size="10" font-weight="700" fill="#b53f2a">G0:</text>`;
    g0Arr.forEach((v, i) => {
      const cx = xOf(i), bw = 28;
      const y = syG0(v), bh = pt + plotH - y;
      s += `<rect x="${(cx - bw / 2).toFixed(1)}" y="${y.toFixed(1)}" width="${bw}" height="${bh.toFixed(1)}" rx="5" fill="#dc5239" opacity="0.28"><title>L${i} sta-tok G0 = ${(v * 100).toFixed(1)}%</title></rect>`;
      s += `<text x="${cx.toFixed(1)}" y="${H - 34}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#171a21">L${i}</text>`;
      s += `<text x="${cx.toFixed(1)}" y="${H - 18}" text-anchor="middle" font-size="10" font-weight="700" fill="#b53f2a">${Math.round(v * 100)}%</text>`;
    });

    // diag-tok flat G0 reference line
    const diagPts = diagG0.map((v, i) => `${xOf(i).toFixed(1)},${syG0(v).toFixed(1)}`).join(" ");
    s += `<polyline points="${diagPts}" fill="none" stroke="#0c7475" stroke-width="2" stroke-dasharray="5 4"/>`;
    s += `<text x="${W - pr - 4}" y="${H - 3}" text-anchor="end" font-size="9.5" font-weight="700" fill="#0c7475">--- diag-tok G0 (~6% flat across L0–L11)</text>`;

    // Token Gate g(x_t) polyline overlaid with crisp haloed value tags above each dot
    const gatePts = gateArr.map((g, i) => `${xOf(i).toFixed(1)},${syGate(g).toFixed(1)}`).join(" ");
    s += `<polyline points="${gatePts}" fill="none" stroke="#1d6fd8" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>`;
    gateArr.forEach((g, i) => {
      const cx = xOf(i), cy = syGate(g);
      s += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.5" fill="#1d6fd8" stroke="#fff" stroke-width="1.5"><title>L${i} mean g(x_t) = ${g.toFixed(3)}</title></circle>`;
      s += `<text x="${cx.toFixed(1)}" y="${(cy - 10).toFixed(1)}" text-anchor="middle" font-size="10" font-weight="750" fill="#1d6fd8" paint-order="stroke" stroke="#ffffff" stroke-width="3" stroke-linejoin="round">${g.toFixed(2)}</text>`;
    });
    svg.innerHTML = s;

    // 2. Causal Stage-Surgery Table
    const cs = p6.deep[state.p6SurgeryArm].causal_surgery;
    const labels = {
      baseline: "Baseline (learned g(x))",
      freeze_token_gates: "Freeze Token Gates (g → mean)",
      stage1_copy_L0_4: "Stage 1 Copy (L0–L4 g=0)",
      stage2_compose_L5_7: "Stage 2 Compose (L5–L7 g=1)",
      stage3_copy_L8_11: "Stage 3 Copy (L8–L11 g=0)",
      top8_ind_compose: "Top-8 Ind Heads Only (g=1)",
      all_copy_g0: "All Copy (g=0)",
      all_compose_g1: "All Compose (g=1)",
    };
    const fmtPpl = (v) => (v >= 1000 ? `${(v / 1000).toFixed(1)}K` : v >= 100 ? v.toFixed(0) : v.toFixed(2));
    $("#p6-surgery-table").innerHTML = `
      <table class="score-table">
        <thead>
          <tr>
            <th>Intervention (${state.p6SurgeryArm})</th>
            <th>Code PPL</th>
            <th>Math PPL</th>
            <th>Ind Copy</th>
            <th>Math Alg</th>
            <th>Non-Comm</th>
          </tr>
        </thead>
        <tbody>
          ${Object.keys(labels)
            .map((k) => {
              const r = cs[k];
              const isBase = k === "baseline";
              const isTop8 = k === "top8_ind_compose";
              return `
                <tr style="${isBase ? "background:rgba(15,139,141,0.06)" : isTop8 ? "background:rgba(220,82,57,0.06)" : ""}">
                  <td><strong>${labels[k]}</strong></td>
                  <td>${fmtPpl(r.ppls.code)}</td>
                  <td>${fmtPpl(r.ppls.math)}</td>
                  <td class="${r.ind_copy_acc >= 0.9 ? "best-cell" : ""}">${(r.ind_copy_acc * 100).toFixed(1)}%</td>
                  <td>${(r.math_acc * 100).toFixed(0)}% (${r.math_margin >= 0 ? "+" : ""}${r.math_margin.toFixed(2)})</td>
                  <td>${(r.noncomm_acc * 100).toFixed(0)}% (${r.noncomm_margin >= 0 ? "+" : ""}${r.noncomm_margin.toFixed(2)})</td>
                </tr>`;
            })
            .join("")}
        </tbody>
      </table>
    `;

    // 3. 2.5B Learning Curves SVG
    const cSvg = $("#p6-curve-svg");
    const cW = 540, cH = 270, cpl = 48, cpr = 24, cpt = 24, cpb = 40;
    const arms124 = [
      { k: "std-swiglu", col: "#647082", lbl: "std-swiglu (2.0863)" },
      { k: "sta-tok-swiglu", col: "#dc5239", lbl: "sta-tok (2.0764)" },
      { k: "diag-tok-swiglu", col: "#0c7475", lbl: "diag-tok (2.0725)" },
    ];
    const minY = 2.02, maxY = 2.65;
    const cxOf = (tok) => cpl + ((tok - 300e6) / (2500e6 - 300e6)) * (cW - cpl - cpr);
    const cyOf = (v) => cpt + (1 - (Math.min(Math.max(v, minY), maxY) - minY) / (maxY - minY)) * (cH - cpt - cpb);

    let csHtml = "";
    for (const yv of [2.05, 2.20, 2.35, 2.50, 2.65]) {
      const y = cyOf(yv);
      csHtml += `<line x1="${cpl}" y1="${y}" x2="${cW - cpr}" y2="${y}" stroke="#eceae3"/>`;
      csHtml += `<text x="${cpl - 6}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#5a6270">${yv.toFixed(2)}</text>`;
    }
    for (const tv of [500e6, 1000e6, 1500e6, 2000e6, 2500e6]) {
      const x = cxOf(tv);
      csHtml += `<line x1="${x}" y1="${cpt}" x2="${x}" y2="${cH - cpb}" stroke="#f2f0ea"/>`;
      csHtml += `<text x="${x}" y="${cH - 18}" text-anchor="middle" font-size="10.5" fill="#5a6270">${(tv / 1e9).toFixed(1)}B</text>`;
    }
    arms124.forEach((a, idx) => {
      const curve = p6.runs[a.k].curve || {};
      const pts = Object.entries(curve)
        .map(([tk, v]) => [Number(tk), Number(v)])
        .filter(([tk]) => tk >= 300e6)
        .sort((x, y) => x[0] - y[0]);
      const pstr = pts.map(([tk, v]) => `${cxOf(tk).toFixed(1)},${cyOf(v).toFixed(1)}`).join(" ");
      csHtml += `<polyline points="${pstr}" fill="none" stroke="${a.col}" stroke-width="${a.k === "std-swiglu" ? 2 : 2.6}" stroke-dasharray="${a.k === "std-swiglu" ? "5 4" : ""}"/>`;
      const lx = cW - 155, ly = cpt + 10 + idx * 17;
      csHtml += `<line x1="${lx}" y1="${ly}" x2="${lx + 16}" y2="${ly}" stroke="${a.col}" stroke-width="2.5"/>`;
      csHtml += `<text x="${lx + 22}" y="${ly + 4}" font-size="10.5" font-weight="650" fill="${a.col}">${a.lbl}</text>`;
    });
    cSvg.innerHTML = csHtml;

    // 4. 124M Stage-by-Stage Token Gate Highlighter
    const stageVals = tr[state.p6Stage];
    const box = $("#p6-token-heatmap");
    if (stageVals) {
      const minG = Math.min(...stageVals), maxG = Math.max(...stageVals);
      const meanG = stageVals.reduce((a, b) => a + b, 0) / stageVals.length;
      box.innerHTML = tr.tokens
        .map((tk, i) => {
          const g = stageVals[i];
          // Map relative to 0.35..0.70 so Stage 2 (blue) and Stage 3 (coral) visually pop!
          const norm = Math.max(0, Math.min(1, (g - 0.38) / 0.30));
          const rCol = Math.round(35 + norm * 192);
          const gCol = Math.round(120 - Math.abs(norm - 0.5) * 40);
          const bCol = Math.round(215 - norm * 165);
          const bg = `rgba(${rCol},${gCol},${bCol},0.28)`;
          const display = tk === "\n" ? "↵\n" : tk;
          return `<span class="hm-tok" style="background:${bg};color:#171a21" title="Token ${i}: ${esc(JSON.stringify(tk))} | g(x_t) = ${g.toFixed(3)}">${esc(display)}</span>`;
        })
        .join("");
      $("#p6-tok-stats").innerHTML =
        `124M <code>sta-tok-swiglu</code> · Domain <strong>${state.p6Domain}</strong> · Stage range: <strong>${minG.toFixed(3)}</strong> → <strong>${maxG.toFixed(3)}</strong> (mean <strong>${meanG.toFixed(3)}</strong>).`;
    }

    // 5. Full 124M Scorecard Table
    const order124 = ["diag-tok-swiglu", "sta-tok-swiglu", "std-swiglu"];
    $("#p6-scorecard-table").innerHTML = `
      <table class="score-table">
        <thead>
          <tr>
            <th>Arm (124M × 2.5B)</th>
            <th>Val Mix (PPL)</th>
            <th>Prose</th>
            <th>Code</th>
            <th>Math</th>
            <th>HellaSwag 2K</th>
            <th>Ind Copy</th>
            <th>60-Probe</th>
            <th>Math Alg</th>
            <th>Non-Comm Margin</th>
            <th>Multi-Hop</th>
          </tr>
        </thead>
        <tbody>
          ${order124
            .map((arm) => {
              const r = p6.runs[arm], pr = p6.probes[arm], p = pr.probes;
              const dom = r.best_domain_val_loss;
              return `
                <tr>
                  <td><span class="dot" style="background:${CM_COLORS[arm]};margin-right:7px"></span><strong>${arm}</strong></td>
                  <td class="${arm === "diag-tok-swiglu" ? "best-cell" : ""}">${r.best_val_loss.toFixed(4)} (${r.best_val_ppl.toFixed(2)})</td>
                  <td class="${arm === "diag-tok-swiglu" ? "best-cell" : ""}">${dom.prose.toFixed(4)}</td>
                  <td class="${arm === "diag-tok-swiglu" ? "best-cell" : ""}">${dom.code.toFixed(4)}</td>
                  <td class="${arm === "diag-tok-swiglu" ? "best-cell" : ""}">${dom.math.toFixed(4)}</td>
                  <td class="${arm === "diag-tok-swiglu" ? "best-cell" : ""}">${(pr.hellaswag_2k.acc_norm * 100).toFixed(1)}%</td>
                  <td class="${arm === "sta-tok-swiglu" ? "best-cell" : ""}">${(pr.induction_copy.acc * 100).toFixed(1)}%</td>
                  <td class="${arm !== "std-swiglu" ? "best-cell" : ""}">${(pr.probes_overall_acc * 100).toFixed(1)}%</td>
                  <td class="${p.math_arithmetic_algebra.acc >= 0.8 ? "best-cell" : ""}">${(p.math_arithmetic_algebra.acc * 100).toFixed(0)}% (${p.math_arithmetic_algebra.mean_margin >= 0 ? "+" : ""}${p.math_arithmetic_algebra.mean_margin.toFixed(2)})</td>
                  <td class="${arm === "sta-tok-swiglu" ? "best-cell" : ""}">${(p.noncomm_order_reasoning.acc * 100).toFixed(0)}% (${p.noncomm_order_reasoning.mean_margin >= 0 ? "+" : ""}${p.noncomm_order_reasoning.mean_margin.toFixed(2)})</td>
                  <td class="${arm === "diag-tok-swiglu" ? "best-cell" : ""}">${(p.multi_hop_entity_tracking.acc * 100).toFixed(0)}%</td>
                </tr>`;
            })
            .join("")}
        </tbody>
      </table>
    `;
  }

  // ==================== INTERACTION WIRING ====================
  function renderActiveTab() {
    if (state.tab === "xray") renderXray();
    else if (state.tab === "brain") renderBrain();
    else if (state.tab === "identity") renderIdentity();
    else if (state.tab === "universe") renderUniverse();
    else if (state.tab === "scorecard") renderScorecard();
    else if (state.tab === "codemath") renderCodeMath();
    else if (state.tab === "scale124m") renderScale124m();
  }

  function wireEvents() {
    $$("#global-model-switcher .model-btn").forEach((b) =>
      b.addEventListener("click", () => {
        state.arm = b.dataset.arm;
        $$("#global-model-switcher .model-btn").forEach((x) => x.classList.toggle("active", x.dataset.arm === state.arm));
        // Auto-select top induction head for this arm on Brain/Xray
        const top = DATA.arms[state.arm].circuit_atlas.top_induction_heads[0];
        if (top) {
          state.xrayLayer = top.layer;
          state.xrayHead = top.head;
          state.brainLayer = top.layer;
          state.brainHead = top.head;
          $("#xray-layer-slider").value = top.layer;
          $("#xray-head-slider").value = top.head;
        }
        renderActiveTab();
      })
    );

    $$(".tab-btn").forEach((b) =>
      b.addEventListener("click", () => {
        state.tab = b.dataset.tab;
        $$(".tab-btn").forEach((x) => x.classList.toggle("active", x.dataset.tab === state.tab));
        $$(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${state.tab}`));
        renderActiveTab();
      })
    );

    $("#xray-layer-slider").addEventListener("input", (e) => {
      state.xrayLayer = Number(e.target.value);
      renderXray();
    });
    $("#xray-head-slider").addEventListener("input", (e) => {
      state.xrayHead = Number(e.target.value);
      renderXray();
    });

    $$("#surgery-mode-toggle .seg-btn").forEach((b) =>
      b.addEventListener("click", () => {
        state.surgeryMode = b.dataset.mode;
        renderXray();
      })
    );

    $("#run-custom-btn").addEventListener("click", runCustomPrompt);
    $("#custom-prompt-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter") runCustomPrompt();
    });

    $("#global-gate-slider").addEventListener("input", (e) => {
      state.surgerySliderIdx = Number(e.target.value);
      renderBrain();
    });

    $("#anatomy-layer-slider").addEventListener("input", (e) => {
      state.anatomyLayer = Number(e.target.value);
      renderIdentity();
    });

    $$("#universe-layer-toggle .seg-btn").forEach((b) =>
      b.addEventListener("click", () => {
        state.universeLayer = b.dataset.layer;
        $$("#universe-layer-toggle .seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.layer === state.universeLayer));
        renderUniverse();
      })
    );
    $("#relation-select").addEventListener("change", (e) => {
      state.relation = e.target.value;
      drawUniverse3D();
      renderAnalogyBreakdown();
    });

    $$("#cm-domain-toggle .seg-btn").forEach((b) =>
      b.addEventListener("click", () => {
        state.cmDomain = b.dataset.dom;
        $$("#cm-domain-toggle .seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.dom === state.cmDomain));
        renderCodeMath();
      })
    );
    $$("#cm-metric-toggle .seg-btn").forEach((b) =>
      b.addEventListener("click", () => {
        state.cmMetric = b.dataset.metric;
        $$("#cm-metric-toggle .seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.metric === state.cmMetric));
        renderCodeMath();
      })
    );

    $$("#p6-domain-toggle .seg-btn").forEach((b) =>
      b.addEventListener("click", () => {
        state.p6Domain = b.dataset.dom;
        $$("#p6-domain-toggle .seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.dom === state.p6Domain));
        renderScale124m();
      })
    );
    $$("#p6-surgery-arm-toggle .seg-btn").forEach((b) =>
      b.addEventListener("click", () => {
        state.p6SurgeryArm = b.dataset.arm;
        $$("#p6-surgery-arm-toggle .seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.arm === state.p6SurgeryArm));
        renderScale124m();
      })
    );
    $$("#p6-stage-toggle .seg-btn").forEach((b) =>
      b.addEventListener("click", () => {
        state.p6Stage = b.dataset.stage;
        $$("#p6-stage-toggle .seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.stage === state.p6Stage));
        renderScale124m();
      })
    );

    // 3D Orbit + Hover Tooltip
    const canvas = $("#universe-canvas");
    const tip = $("#word-tooltip");
    let dragging = false, lastX = 0, lastY = 0;

    canvas.addEventListener("pointerdown", (e) => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener("pointerup", () => { dragging = false; });
    canvas.addEventListener("pointermove", (e) => {
      if (dragging) {
        state.yaw += (e.clientX - lastX) * 0.008;
        state.pitch = Math.max(-1.4, Math.min(1.4, state.pitch + (e.clientY - lastY) * 0.008));
        lastX = e.clientX;
        lastY = e.clientY;
        drawUniverse3D();
        tip.hidden = true;
        return;
      }
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      let hit = null, bestD = 16;
      for (const item of projectedPoints) {
        const d = Math.hypot(item.p.sx - mx, item.p.sy - my);
        if (d < bestD) { bestD = d; hit = item; }
      }
      if (hit) {
        const wd = hit.wd;
        tip.hidden = false;
        tip.style.left = `${Math.min(rect.width - 230, mx + 14)}px`;
        tip.style.top = `${Math.max(8, my - 10)}px`;
        tip.innerHTML = `
          <strong>"${esc(wd.word)}"</strong> <span style="opacity:0.7">(${CAT_META[wd.category].label})</span><br/>
          G0: ${(wd.grades[0] * 100).toFixed(0)}% · G1: ${(wd.grades[1] * 100).toFixed(0)}% · G2: ${(wd.grades[2] * 100).toFixed(0)}%<br/>
          Light-cone: r=${wd.r_space.toFixed(2)}, |t|=${wd.t_abs.toFixed(2)}
        `;
      } else {
        tip.hidden = true;
      }
    });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      state.zoom = Math.max(0.6, Math.min(2.2, state.zoom * (e.deltaY > 0 ? 0.93 : 1.07)));
      drawUniverse3D();
    }, { passive: false });
  }

  // Boot
  renderSentencePills();
  wireEvents();
  checkLiveServer();
  renderActiveTab();
})();
