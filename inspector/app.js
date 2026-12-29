/* ==========================================================================
   124M Live Trace & Surgery Studio — Frontend Controller
   Connects to scripts/serve_124m_inspector.py (http://127.0.0.1:8767)
   ========================================================================== */

(function () {
  "use strict";

  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));

  const ARMS = ["std-swiglu", "diag-tok-swiglu", "sta-tok-swiglu"];
  const ARM_META = {
    "std-swiglu": { short: "std", label: "std-swiglu", color: "#5b6476", cls: "arm-std", sub: "Standard MHA + SwiGLU" },
    "diag-tok-swiglu": { short: "diag-tok", label: "diag-tok-swiglu", color: "#0d7c7b", cls: "arm-diag", sub: "1D Token-Gated Attention" },
    "sta-tok-swiglu": { short: "sta-tok", label: "sta-tok-swiglu", color: "#d94f34", cls: "arm-sta", sub: "Cl(3,1) Spacetime Token-Gated" },
  };
  const GRADE_COLORS = ["#d94f34", "#e69f00", "#0d7c7b", "#2563eb", "#7c3aed"];
  const GRADE_LABELS = ["G0", "G1", "G2", "G3", "G4"];

  const state = {
    health: null,
    presets: [],
    activePreset: "algebra",
    mode: "free", // "free" | "lockstep"
    spineArm: "sta-tok-swiglu",
    maxNew: 32,
    temperature: 0.0,
    seed: 42,
    overlay: "confidence", // "confidence" | "s2" | "s3" | "g0"
    surgeryPreset: "none",
    surgeryTarget: "both",
    compareSurgery: true,
    customStages: { s1: "auto", s2: "auto", s3: "auto" },
    customTop8: false,

    // Active run data
    data: null,
    originalPrompt: "",
    forkedFrom: null, // {arm, pos, chosenTok, promptIds}

    // Oscilloscope & Step Microscope selection
    oscArm: "sta-tok-swiglu",
    oscShowSurg: false,
    selArm: "sta-tok-swiglu",
    selPos: 0,
    selSurgeried: false,
    microArm: "sta-tok-swiglu",
    microCache: null,
    busy: false,
  };

  function esc(str) {
    return String(str).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function visTok(tok) {
    if (tok === "\n") return "↵\n";
    return tok.replace(/\n/g, "↵\n");
  }

  function visTokChip(tok) {
    if (tok === "\n") return "↵";
    if (tok === " ") return "␣";
    return tok.replace(/\n/g, "↵");
  }

  function setStatus(mode, text) {
    const dot = $("#status-dot");
    const lbl = $("#status-text");
    dot.className = "status-dot" + (mode === "busy" ? " busy" : mode === "err" ? " err" : "");
    lbl.textContent = text;
  }

  // ---- Tooltip ----
  const tipEl = $("#tooltip");
  function showTip(evt, html) {
    tipEl.innerHTML = html;
    tipEl.classList.add("visible");
    moveTip(evt);
  }
  function moveTip(evt) {
    if (!tipEl.classList.contains("visible")) return;
    const r = tipEl.getBoundingClientRect();
    let x = evt.clientX + 14;
    let y = evt.clientY + 14;
    if (x + r.width > window.innerWidth - 10) x = evt.clientX - r.width - 14;
    if (y + r.height > window.innerHeight - 10) y = evt.clientY - r.height - 14;
    tipEl.style.left = `${Math.max(8, x)}px`;
    tipEl.style.top = `${Math.max(8, y)}px`;
  }
  function hideTip() {
    tipEl.classList.remove("visible");
  }

  // ---- Color helpers ----
  function gateColorBg(g) {
    // Copy (<0.46) = blue tint, Neutral (~0.50) = warm neutral, Compose (>0.55) = coral/teal tint
    const t = Math.max(-1, Math.min(1, (g - 0.50) / 0.14));
    if (t < 0) {
      const a = 0.08 + Math.abs(t) * 0.30;
      return `rgba(37, 99, 235, ${a.toFixed(3)})`;
    }
    const a = 0.06 + t * 0.30;
    return `rgba(217, 79, 52, ${a.toFixed(3)})`;
  }

  function gateHeatCell(g) {
    // 0.30..0.70 continuous blue -> ivory -> coral
    const t = Math.max(0, Math.min(1, (g - 0.32) / 0.38));
    if (t < 0.5) {
      const u = t / 0.5;
      const r = Math.round(37 + u * (246 - 37));
      const gr = Math.round(99 + u * (245 - 99));
      const b = Math.round(235 + u * (240 - 235));
      return `rgb(${r},${gr},${b})`;
    }
    const u = (t - 0.5) / 0.5;
    const r = Math.round(246 + u * (217 - 246));
    const gr = Math.round(245 + u * (79 - 245));
    const b = Math.round(240 + u * (52 - 240));
    return `rgb(${r},${gr},${b})`;
  }

  function tokenBgStyle(trace, pos, isPrompt) {
    if (isPrompt) return "";
    if (state.overlay === "confidence") {
      const p = trace.actual_prob[pos];
      if (p == null) return "";
      if (p >= 0.75) return "background:rgba(13,124,123,0.18)";
      if (p >= 0.40) return "background:rgba(13,124,123,0.08)";
      if (p >= 0.18) return "background:rgba(201,122,22,0.18)";
      return "background:rgba(217,79,52,0.25)";
    }
    if (state.overlay === "s2" && trace.stage_gates) {
      return `background:${gateColorBg(trace.stage_gates.s2[pos])}`;
    }
    if (state.overlay === "s3" && trace.stage_gates) {
      return `background:${gateColorBg(trace.stage_gates.s3[pos])}`;
    }
    if (state.overlay === "g0" && trace.g0_stages) {
      const g0 = trace.g0_stages.s1[pos];
      const a = Math.max(0.04, Math.min(0.42, (g0 - 0.06) * 0.65));
      return `background:rgba(217,79,52,${a.toFixed(3)})`;
    }
    return "";
  }

  function buildSurgeryPayload() {
    return {
      preset: state.surgeryPreset,
      target: state.surgeryTarget,
      stages: { ...state.customStages },
      flip_top8: state.customTop8,
    };
  }

  // ---- API calls ----
  async function initHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      state.health = data;
      state.presets = data.presets || [];
      setStatus("ok", `${data.device.toUpperCase()} · ${data.arms.length}×124M Loaded`);
      renderPresets();
      // Load default preset and run initial 3-way trace!
      const p0 = state.presets.find((p) => p.id === state.activePreset) || state.presets[0];
      if (p0) {
        $("#prompt-input").value = p0.prompt;
        state.originalPrompt = p0.prompt;
        await runGenerate();
      }
    } catch (err) {
      setStatus("err", "Server unreachable");
      $("#models-grid").innerHTML = `<div class="card" style="grid-column:1/-1;color:#b91c1c;">Could not connect to 124M server: ${esc(err.message)}</div>`;
    }
  }

  async function runGenerate(forcedPromptIds = null) {
    if (state.busy) return;
    const prompt = $("#prompt-input").value;
    if (!forcedPromptIds && !prompt.trim()) return;

    state.busy = true;
    $("#run-btn").disabled = true;
    setStatus("busy", "Running 3×124M trace…");

    try {
      const body = {
        prompt,
        prompt_ids: forcedPromptIds,
        max_new_tokens: state.maxNew,
        temperature: state.temperature,
        top_p: 0.95,
        seed: state.seed,
        mode: state.mode,
        spine_arm: state.spineArm,
        surgery: buildSurgeryPayload(),
        compare_surgery: state.compareSurgery,
      };
      const res = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "generate failed");

      state.data = data;
      setStatus("ok", `${(state.health?.device || "MPS").toUpperCase()} · 3×124M · ${Math.round(data.elapsed_ms)} ms`);

      // Default selection: last prompt token (predicting first generated token!)
      state.selArm = "sta-tok-swiglu";
      state.selSurgeried = false;
      state.selPos = Math.max(0, data.prompt_len - 1);
      state.microArm = "sta-tok-swiglu";

      const hasSurgDiff = data.surgeried && Object.keys(data.surgeried).length > 0;
      $("#osc-surg-wrap").style.display = hasSurgDiff ? "inline-flex" : "none";
      if (!hasSurgDiff) {
        state.oscShowSurg = false;
        $("#osc-show-surg").checked = false;
      }

      renderForkBanner();
      renderPromptDisagreement();
      renderModelsGrid();
      renderOscilloscope();
      await fetchStepMicroscope();
    } catch (err) {
      setStatus("err", `Error: ${err.message}`);
    } finally {
      state.busy = false;
      $("#run-btn").disabled = false;
    }
  }

  async function fetchStepMicroscope() {
    const d = state.data;
    if (!d) return;
    const srcTrace = (state.selSurgeried && d.surgeried?.[state.selArm]) ? d.surgeried[state.selArm] : d.traces[state.selArm];
    if (!srcTrace) return;

    const isSharedPrefix = state.selPos < d.prompt_len || (d.mode === "lockstep" && !state.selSurgeried);
    $("#micro-latency").textContent = "Inspecting…";
    try {
      const res = await fetch("/api/inspect_step", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          token_ids: srcTrace.token_ids,
          pos: state.selPos,
          arm: state.selArm,
          all_arms: isSharedPrefix,
          surgery: buildSurgeryPayload(),
          apply_surgery: state.selSurgeried || (!d.compare_surgery && state.surgeryPreset !== "none"),
        }),
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json.error || "inspect failed");
      state.microCache = { ...json, isSharedPrefix, srcTrace };
      $("#micro-latency").textContent = `${Math.round(json.elapsed_ms)} ms`;
      if (!json.results[state.microArm]) {
        state.microArm = state.selArm;
        $$("#micro-arm-seg .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.microArm === state.microArm));
      }
      renderMicroscope();
    } catch (err) {
      $("#micro-latency").textContent = `Err: ${err.message}`;
    }
  }

  // ---- Fork from clicked token ----
  async function forkWithCandidate(pos, chosenId, chosenTok) {
    const d = state.data;
    if (!d) return;
    const srcTrace = (state.selSurgeried && d.surgeried?.[state.selArm]) ? d.surgeried[state.selArm] : d.traces[state.selArm];
    if (!srcTrace) return;
    const newPromptIds = [...srcTrace.token_ids.slice(0, pos + 1), Number(chosenId)];
    state.forkedFrom = {
      arm: state.selArm,
      pos,
      chosenTok,
      promptIds: newPromptIds,
    };
    await runGenerate(newPromptIds);
  }

  // ---- Rendering ----
  function renderPresets() {
    $("#preset-strip").innerHTML = state.presets
      .map(
        (p) => `<button class="pill-btn ${p.id === state.activePreset ? "active" : ""}" data-preset="${esc(p.id)}">${esc(p.label)}</button>`
      )
      .join("");
    $$("#preset-strip .pill-btn").forEach((btn) =>
      btn.addEventListener("click", () => {
        const p = state.presets.find((x) => x.id === btn.dataset.preset);
        if (!p) return;
        state.activePreset = p.id;
        state.forkedFrom = null;
        state.originalPrompt = p.prompt;
        $("#prompt-input").value = p.prompt;
        $$("#preset-strip .pill-btn").forEach((b) => b.classList.toggle("active", b.dataset.preset === p.id));
        runGenerate();
      })
    );
  }

  function renderForkBanner() {
    const el = $("#fork-banner");
    if (!state.forkedFrom) {
      el.style.display = "none";
      return;
    }
    el.style.display = "flex";
    $("#fork-banner-text").innerHTML = `<strong>✂ Branched Rollout Active:</strong> Forced token <code>${esc(JSON.stringify(state.forkedFrom.chosenTok))}</code> after position #${state.forkedFrom.pos} (prefix length now ${state.forkedFrom.promptIds.length} tokens).`;
  }

  function renderPromptDisagreement() {
    const d = state.data;
    if (!d) return;
    const pLen = d.prompt_len;
    const dis = d.disagreement || [];
    let worstPos = 0, worstTv = -1;
    for (let i = 0; i < Math.min(pLen, dis.length); i++) {
      if (dis[i].max_tv > worstTv) {
        worstTv = dis[i].max_tv;
        worstPos = i;
      }
    }
    const worstTok = d.prompt_tokens[worstPos] ?? "";
    $("#disagree-summary").innerHTML =
      `Peak 3-way prompt disagreement at <strong>#${worstPos}</strong> <code>${esc(JSON.stringify(worstTok))}</code> ` +
      `(TV = <strong>${(worstTv * 100).toFixed(1)}%</strong>; sta vs diag = ${(dis[worstPos]?.sta_vs_diag * 100 || 0).toFixed(1)}%). Click any prompt token to compare all 3 next-token distributions.`;

    const html = d.prompt_tokens
      .map((tok, i) => {
        const tv = dis[i]?.max_tv || 0;
        const alpha = Math.min(0.45, tv * 0.72);
        const bg = tv > 0.08 ? `background:rgba(217,79,52,${alpha.toFixed(3)})` : "background:#f1efe9";
        const sel = state.selPos === i && !state.selSurgeried ? "selected" : "";
        const mark = !dis[i]?.top1_agree ? "diverge-mark" : "";
        return `<span class="tok ${sel} ${mark}" style="${bg}" data-prompt-pos="${i}">${esc(visTokChip(tok))}</span>`;
      })
      .join("");
    $("#prompt-strip").innerHTML = html;

    $$("#prompt-strip .tok").forEach((el) => {
      const pos = Number(el.dataset.promptPos);
      el.addEventListener("click", () => selectToken(state.selArm, pos, false));
      el.addEventListener("mousemove", (e) => {
        const info = dis[pos] || {};
        const rows = ARMS.map((a) => {
          const top1 = d.traces[a]?.top_k?.[pos]?.[0];
          return `<div><span class="dot" style="background:${ARM_META[a].color};margin-right:5px"></span><strong>${ARM_META[a].short}:</strong> <code>${esc(JSON.stringify(top1?.tok || ""))}</code> (${((top1?.p || 0) * 100).toFixed(1)}%)</div>`;
        }).join("");
        showTip(
          e,
          `<div class="tt-title">Prompt #${pos}: ${esc(JSON.stringify(d.prompt_tokens[pos]))}</div>` +
            `<div class="tt-mono">3-Way Max TV: <strong>${((info.max_tv || 0) * 100).toFixed(1)}%</strong> · sta↔diag: ${((info.sta_vs_diag || 0) * 100).toFixed(1)}%</div>` +
            `<div style="margin-top:4px">${rows}</div>`
        );
      });
      el.addEventListener("mouseleave", hideTip);
    });
  }

  function renderModelsGrid() {
    const d = state.data;
    if (!d) return;
    const pLen = d.prompt_len;

    $("#models-grid").innerHTML = ARMS.map((arm) => {
      const tr = d.traces[arm];
      if (!tr) return "";
      const meta = ARM_META[arm];
      const surgTr = d.surgeried?.[arm] || null;

      // Summary telemetry over generated tokens
      const genSlice = (arr) => (arr ? arr.slice(pLen) : []);
      const mean = (arr) => (arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : null);
      const s2Mean = tr.stage_gates ? mean(genSlice(tr.stage_gates.s2)) : null;
      const s3Mean = tr.stage_gates ? mean(genSlice(tr.stage_gates.s3)) : null;
      const g0Mean = tr.g0_stages ? mean(genSlice(tr.g0_stages.s1)) : null;

      const tokensHtml = tr.tokens
        .map((tok, i) => {
          const isPrompt = i < pLen;
          const isSel = state.selArm === arm && state.selPos === i && !state.selSurgeried;
          const bg = tokenBgStyle(tr, i, isPrompt);
          // In lockstep mode, underline if this arm's Top-1 prediction at i-1 disagreed with spine token i
          const lockstepDisagree = !isPrompt && d.mode === "lockstep" && tr.actual_rank[i] && tr.actual_rank[i] > 1;
          return `<span class="tok ${isPrompt ? "prompt-tok" : ""} ${isSel ? "selected" : ""} ${lockstepDisagree ? "diverge-mark" : ""}" style="${bg}" data-arm="${arm}" data-pos="${i}" data-surg="0">${esc(visTok(tok))}</span>`;
        })
        .join("");

      let surgHtml = "";
      if (surgTr) {
        // Find first generated token where normal and surgeried diverge
        let firstDiff = -1;
        for (let i = pLen; i < Math.min(tr.token_ids.length, surgTr.token_ids.length); i++) {
          if (tr.token_ids[i] !== surgTr.token_ids[i]) {
            firstDiff = i;
            break;
          }
        }
        const diffLabel = firstDiff >= 0 ? `diverges at gen #${firstDiff - pLen + 1}` : "identical tokens";
        const sToks = surgTr.tokens
          .slice(pLen)
          .map((tok, idx) => {
            const pos = pLen + idx;
            const changed = pos >= firstDiff && firstDiff >= 0;
            const isSel = state.selArm === arm && state.selPos === pos && state.selSurgeried;
            return `<span class="tok ${changed ? "surg-changed" : ""} ${isSel ? "selected" : ""}" style="${changed ? "background:rgba(109,40,217,0.16)" : ""}" data-arm="${arm}" data-pos="${pos}" data-surg="1">${esc(visTok(tok))}</span>`;
          })
          .join("");
        surgHtml = `
          <div class="surg-diff-box">
            <div class="surg-diff-head">
              <span>⚡ SURGERY (${esc(state.surgeryPreset)})</span>
              <span>${diffLabel} · PPL ${surgTr.gen_ppl ?? "—"}</span>
            </div>
            <div class="token-flow">${sToks}</div>
          </div>`;
      }

      return `
        <div class="model-card ${meta.cls}">
          <div class="model-head">
            <span class="arm-badge"><span class="dot" style="background:${meta.color}"></span>${meta.label}</span>
            <span style="font-size:11px;color:var(--muted);">${d.mode === "lockstep" && d.spine_arm === arm ? "SPINE ★" : meta.sub}</span>
          </div>
          <div class="metrics-mini">
            <span class="metric-chip">Gen PPL: <strong>${tr.gen_ppl ?? "—"}</strong></span>
            ${s2Mean != null ? `<span class="metric-chip">S2 g: <strong>${s2Mean.toFixed(2)}</strong></span>` : ""}
            ${s3Mean != null ? `<span class="metric-chip">S3 g: <strong>${s3Mean.toFixed(2)}</strong></span>` : ""}
            ${g0Mean != null ? `<span class="metric-chip">S1 G0: <strong>${(g0Mean * 100).toFixed(0)}%</strong></span>` : ""}
          </div>
          <div class="trace-box"><div class="token-flow">${tokensHtml}</div></div>
          ${surgHtml}
        </div>`;
    }).join("");

    // Wire token clicks & hover tooltips
    $$("#models-grid .tok").forEach((el) => {
      const arm = el.dataset.arm;
      const pos = Number(el.dataset.pos);
      const isSurg = el.dataset.surg === "1";
      el.addEventListener("click", () => selectToken(arm, pos, isSurg));
      el.addEventListener("mousemove", (e) => {
        const tr = isSurg ? d.surgeried?.[arm] : d.traces[arm];
        if (!tr) return;
        const p = tr.actual_prob[pos];
        const rk = tr.actual_rank[pos];
        const ent = tr.entropy[pos];
        const nextTop = (tr.top_k[pos] || []).slice(0, 3).map((x) => `<code>${esc(JSON.stringify(x.tok))}</code> ${(x.p * 100).toFixed(0)}%`).join(" · ");
        const gateStr = tr.stage_gates
          ? `<div class="tt-mono">Gates g(x): S1=${tr.stage_gates.s1[pos].toFixed(2)} · S2=${tr.stage_gates.s2[pos].toFixed(2)} · S3=${tr.stage_gates.s3[pos].toFixed(2)}</div>`
          : "";
        const g0Str = tr.g0_stages
          ? `<div class="tt-mono">Scalar G0: S1=${(tr.g0_stages.s1[pos] * 100).toFixed(0)}% · S3=${(tr.g0_stages.s3[pos] * 100).toFixed(0)}%</div>`
          : "";
        showTip(
          e,
          `<div class="tt-title">${arm}${isSurg ? " [SURGERY]" : ""} · pos #${pos}: ${esc(JSON.stringify(tr.tokens[pos]))}</div>` +
            `<div class="tt-mono">${p != null ? `Prob=${(p * 100).toFixed(1)}% (rank #${rk}) · ` : ""}Next Entropy=${ent?.toFixed(2) ?? "—"}</div>` +
            gateStr +
            g0Str +
            `<div style="margin-top:4px">Predicts next: ${nextTop}</div>`
        );
      });
      el.addEventListener("mouseleave", hideTip);
    });
  }

  function renderOscilloscope() {
    const d = state.data;
    const svg = $("#osc-svg");
    if (!d || !svg) return;
    const arm = state.oscArm;
    const tr = (state.oscShowSurg && d.surgeried?.[arm]) ? d.surgeried[arm] : d.traces[arm];
    if (!tr || !tr.stage_gates) {
      svg.innerHTML = `<text x="660" y="135" text-anchor="middle" fill="#767d8d" font-size="13">Select a token-gated arm (sta-tok or diag-tok) to view 3-Stage telemetry.</text>`;
      return;
    }

    const W = 1320, H = 275;
    const pl = 56, pr = 60, pt = 28, pb = 62;
    const plotW = W - pl - pr, plotH = H - pt - pb;
    const T = tr.tokens.length;
    const stepX = plotW / Math.max(1, T);
    const xOf = (i) => pl + (i + 0.5) * stepX;

    // Auto-scale gate y-axis cleanly around data (clamped inside 0.0..1.0)
    const allG = [...tr.stage_gates.s1, ...tr.stage_gates.s2, ...tr.stage_gates.s3];
    const gMin = Math.max(0.0, Math.floor((Math.min(...allG) - 0.05) * 10) / 10);
    const gMax = Math.min(1.0, Math.ceil((Math.max(...allG) + 0.05) * 10) / 10);
    const gSpan = Math.max(0.2, gMax - gMin);
    const syG = (v) => pt + (1 - (v - gMin) / gSpan) * plotH;
    const syG0 = (v) => pt + (1 - Math.min(0.85, v) / 0.85) * plotH;

    let s = "";
    // Prompt vs Generated background split
    const splitX = pl + d.prompt_len * stepX;
    s += `<rect x="${pl}" y="${pt}" width="${Math.max(0, splitX - pl).toFixed(1)}" height="${plotH}" fill="rgba(24,26,31,0.035)"/>`;
    s += `<line x1="${splitX.toFixed(1)}" y1="${pt - 6}" x2="${splitX.toFixed(1)}" y2="${pt + plotH}" stroke="#767d8d" stroke-width="1.4" stroke-dasharray="4 3"/>`;
    s += `<text x="${(pl + Math.max(16, (splitX - pl) / 2)).toFixed(1)}" y="${pt - 9}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#767d8d">PROMPT (${d.prompt_len} tok)</text>`;
    s += `<text x="${(splitX + (W - pr - splitX) / 2).toFixed(1)}" y="${pt - 9}" text-anchor="middle" font-size="10.5" font-weight="700" fill="${ARM_META[arm].color}">GENERATED TRACE (${T - d.prompt_len} tok)${state.oscShowSurg ? " · SURGERY" : ""}</text>`;

    // Horizontal gridlines & Left axis (Gate g(x))
    const nTicks = 4;
    for (let k = 0; k <= nTicks; k++) {
      const gv = gMin + (gSpan * k) / nTicks;
      const y = syG(gv);
      s += `<line x1="${pl}" y1="${y.toFixed(1)}" x2="${W - pr}" y2="${y.toFixed(1)}" stroke="#eae7de"/>`;
      s += `<text x="${pl - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" font-size="10" font-family="JetBrains Mono,monospace" fill="#4b5262">${gv.toFixed(2)}</text>`;
    }
    s += `<text x="15" y="${pt + plotH / 2}" transform="rotate(-90 15 ${pt + plotH / 2})" text-anchor="middle" font-size="10.5" font-weight="700" fill="#4b5262">Stage Gate g(xₜ)</text>`;

    // Right axis (Stage 1 G0 %)
    for (const v of [0, 0.2, 0.4, 0.6, 0.8]) {
      const y = syG0(v);
      s += `<text x="${W - pr + 8}" y="${(y + 3.5).toFixed(1)}" font-size="10" font-family="JetBrains Mono,monospace" fill="#d94f34">${Math.round(v * 100)}%</text>`;
    }
    s += `<text x="${W - 14}" y="${pt + plotH / 2}" transform="rotate(90 ${W - 14} ${pt + plotH / 2})" text-anchor="middle" font-size="10.5" font-weight="700" fill="#d94f34">S1 G0 %</text>`;

    // Subtle Stage-1 G0 identity bars in background
    const bw = Math.max(4, Math.min(18, stepX * 0.56));
    tr.g0_stages.s1.forEach((v, i) => {
      const cx = xOf(i), y = syG0(v), bh = pt + plotH - y;
      s += `<rect x="${(cx - bw / 2).toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="2" fill="#d94f34" opacity="0.16"/>`;
    });

    // Selected step highlight cursor
    if (state.selPos >= 0 && state.selPos < T) {
      const cx = xOf(state.selPos);
      s += `<line x1="${cx.toFixed(1)}" y1="${pt}" x2="${cx.toFixed(1)}" y2="${pt + plotH}" stroke="#181a1f" stroke-width="2" opacity="0.75"/>`;
    }

    // 3 Stage gate polylines
    const series = [
      { key: "s1", col: "#c97a16", lbl: "Stage 1 (L0–4)" },
      { key: "s2", col: "#2563eb", lbl: "Stage 2 Copy (L5–7)" },
      { key: "s3", col: "#0d7c7b", lbl: "Stage 3 Compose (L8–11)" },
    ];
    series.forEach((sr) => {
      const arr = tr.stage_gates[sr.key];
      const pts = arr.map((v, i) => `${xOf(i).toFixed(1)},${syG(v).toFixed(1)}`).join(" ");
      s += `<polyline points="${pts}" fill="none" stroke="${sr.col}" stroke-width="2.4" stroke-linejoin="round"/>`;
    });

    // Clickable hit columns + readable x-axis token labels (thinned automatically if T > 44)
    const labelEvery = T > 56 ? 3 : T > 38 ? 2 : 1;
    tr.tokens.forEach((tok, i) => {
      const cx = xOf(i);
      const shortTok = visTokChip(tok).trim().slice(0, 6) || visTokChip(tok);
      if (i % labelEvery === 0 || i === state.selPos) {
        const rot = T > 26 ? `transform="rotate(38 ${cx.toFixed(1)} ${pt + plotH + 14})"` : "";
        const anchor = T > 26 ? "start" : "middle";
        s += `<text x="${cx.toFixed(1)}" y="${pt + plotH + 15}" ${rot} text-anchor="${anchor}" font-size="9.5" font-family="JetBrains Mono,monospace" font-weight="${i === state.selPos ? 800 : 500}" fill="${i === state.selPos ? "#181a1f" : "#5b6476"}">${esc(shortTok)}</text>`;
      }
      s += `<rect class="osc-hit" data-osc-pos="${i}" x="${(pl + i * stepX).toFixed(1)}" y="${pt}" width="${stepX.toFixed(1)}" height="${plotH + 34}" fill="transparent" style="cursor:pointer"/>`;
    });

    // Inline top-left legend inside plot
    let lx = pl + 8;
    series.forEach((sr) => {
      s += `<rect x="${lx}" y="${pt + 6}" width="10" height="3" rx="1.5" fill="${sr.col}"/>`;
      s += `<text x="${lx + 14}" y="${pt + 11}" font-size="10" font-weight="700" fill="${sr.col}">${sr.lbl}</text>`;
      lx += sr.lbl.length * 6.4 + 26;
    });
    s += `<rect x="${lx}" y="${pt + 4}" width="8" height="8" rx="2" fill="#d94f34" opacity="0.32"/>`;
    s += `<text x="${lx + 12}" y="${pt + 11}" font-size="10" font-weight="700" fill="#b53f2a">S1 G0 Bars</text>`;

    svg.innerHTML = s;

    $$("#osc-svg .osc-hit").forEach((el) => {
      const pos = Number(el.dataset.oscPos);
      el.addEventListener("click", () => selectToken(arm, pos, state.oscShowSurg));
      el.addEventListener("mousemove", (e) => {
        showTip(
          e,
          `<div class="tt-title">${arm} · #${pos}: ${esc(JSON.stringify(tr.tokens[pos]))}</div>` +
            `<div class="tt-mono">S1 (L0–4): <strong>${tr.stage_gates.s1[pos].toFixed(3)}</strong></div>` +
            `<div class="tt-mono">S2 Copy (L5–7): <strong>${tr.stage_gates.s2[pos].toFixed(3)}</strong></div>` +
            `<div class="tt-mono">S3 Compose (L8–11): <strong>${tr.stage_gates.s3[pos].toFixed(3)}</strong></div>` +
            `<div class="tt-mono">Stage-1 G0: <strong>${(tr.g0_stages.s1[pos] * 100).toFixed(1)}%</strong> · Stage-3 G0: ${(tr.g0_stages.s3[pos] * 100).toFixed(1)}%</div>`
        );
      });
      el.addEventListener("mouseleave", hideTip);
    });
  }

  function renderMicroscope() {
    const mc = state.microCache;
    if (!mc) return;
    const d = state.data;
    const pos = mc.pos;
    const tokStr = mc.srcTrace.tokens[pos] ?? "";
    const nextActual = mc.srcTrace.tokens[pos + 1];

    $("#micro-title").innerHTML =
      `Step Microscope · Position <code>#${pos}</code> (${esc(JSON.stringify(tokStr))})` +
      ` → predicting <code>#${pos + 1}</code>` +
      (nextActual !== undefined ? ` (emitted: <code>${esc(JSON.stringify(nextActual))}</code>)` : " (end of trace)");

    $("#micro-sub").textContent = mc.isSharedPrefix
      ? "Shared prefix / lockstep step — comparing all 3 models side-by-side on the exact same context."
      : `Divergent Free-Run branch inside ${state.selArm}${state.selSurgeried ? " [SURGERY]" : ""} — click Fork ✂ to branch from any candidate.`;

    // Show/hide arm selector buttons based on available results
    $$("#micro-arm-seg .seg-btn").forEach((b) => {
      const avail = Boolean(mc.results[b.dataset.microArm]);
      b.style.display = avail ? "inline-block" : "none";
      b.classList.toggle("active", b.dataset.microArm === state.microArm);
    });

    // --- Col 1: Next-Token Probabilities + Click-to-Fork ---
    const probsEl = $("#micro-probs");
    const activeRes = mc.results[state.microArm] || Object.values(mc.results)[0];
    if (mc.isSharedPrefix && Object.keys(mc.results).length >= 2) {
      $("#probs-heading").textContent = "3-Way Next-Token Comparison + Fork ✂";
      const colsHtml = ARMS.filter((a) => mc.results[a])
        .map((a) => {
          const preds = mc.results[a].top8.slice(0, 6);
          return `
            <div class="mini-col">
              <div class="mini-col-title"><span class="dot" style="background:${ARM_META[a].color}"></span>${ARM_META[a].short}</div>
              ${preds
                .map(
                  (p) => `
                  <div class="mini-pred" style="cursor:pointer" data-fork-id="${p.id}" data-fork-tok="${esc(p.tok)}" title="Click to fork with ${esc(JSON.stringify(p.tok))}">
                    <span class="mini-pred-tok">${esc(visTokChip(p.tok))}</span>
                    <span style="color:${ARM_META[a].color};font-weight:700">${(p.p * 100).toFixed(1)}%</span>
                  </div>`
                )
                .join("")}
            </div>`;
        })
        .join("");

      const forkRows = (activeRes?.top8 || [])
        .slice(0, 5)
        .map(
          (p) => `
          <div class="prob-row">
            <span class="prob-tok" title="${esc(JSON.stringify(p.tok))}">${esc(visTokChip(p.tok))}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${(p.p * 100).toFixed(1)}%;background:${ARM_META[state.microArm].color}"></div></div>
            <span style="text-align:right;font-weight:700">${(p.p * 100).toFixed(1)}%</span>
            <button class="fork-mini" data-fork-id="${p.id}" data-fork-tok="${esc(p.tok)}">Fork ✂</button>
          </div>`
        )
        .join("");

      probsEl.innerHTML = `<div class="three-way-probs" style="margin-bottom:10px">${colsHtml}</div><div style="font-size:11px;font-weight:700;color:var(--muted);margin-bottom:5px;">FORK FROM ${ARM_META[state.microArm].label.toUpperCase()} CANDIDATES:</div>${forkRows}`;
    } else if (activeRes) {
      $("#probs-heading").textContent = `Top-8 Next Tokens (${ARM_META[state.microArm].short}) + Fork ✂`;
      probsEl.innerHTML = activeRes.top8
        .map(
          (p) => `
          <div class="prob-row">
            <span class="prob-tok" title="${esc(JSON.stringify(p.tok))}">${esc(visTokChip(p.tok))}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${(p.p * 100).toFixed(1)}%;background:${ARM_META[state.microArm].color}"></div></div>
            <span style="text-align:right;font-weight:700">${(p.p * 100).toFixed(1)}%</span>
            <button class="fork-mini" data-fork-id="${p.id}" data-fork-tok="${esc(p.tok)}">Fork ✂</button>
          </div>`
        )
        .join("");
    }

    $$("#micro-probs [data-fork-id]").forEach((btn) =>
      btn.addEventListener("click", () => forkWithCandidate(pos, btn.dataset.forkId, btn.dataset.forkTok))
    );

    // --- Col 2: 12-Layer Logit Lens ---
    const lensEl = $("#micro-lens");
    if (activeRes && activeRes.logit_lens) {
      const fTok = activeRes.final_top1.tok;
      $("#lens-heading").textContent = `12-Layer Logit Lens (${ARM_META[state.microArm].short} → ${JSON.stringify(visTokChip(fTok))})`;
      const col = ARM_META[state.microArm].color;
      lensEl.innerHTML = `
        <table class="lens-table">
          <thead>
            <tr><th>Layer</th><th>Stage</th><th>Layer Top-1</th><th>P(top-1)</th><th>P(final)</th></tr>
          </thead>
          <tbody>
            ${activeRes.logit_lens
              .map((row) => {
                const st = row.layer < 5 ? ["S1", "s1"] : row.layer < 8 ? ["S2", "s2"] : ["S3", "s3"];
                const t1 = row.top3[0];
                const matches = t1.id === activeRes.final_top1.id;
                const fp = row.final_top1_p * 100;
                return `
                  <tr>
                    <td><strong>L${row.layer}</strong></td>
                    <td><span class="stage-tag ${st[1]}">${st[0]}</span></td>
                    <td style="font-weight:${matches ? 800 : 500};color:${matches ? col : "var(--ink)"}">${esc(visTokChip(t1.tok))}</td>
                    <td>${(t1.p * 100).toFixed(0)}%</td>
                    <td style="width:94px;">
                      <div style="display:flex;align-items:center;gap:5px;">
                        <div class="bar-track" style="flex:1;height:7px"><div class="bar-fill" style="width:${fp.toFixed(1)}%;background:${col}"></div></div>
                        <span style="min-width:28px;text-align:right;font-size:10px">${fp.toFixed(0)}%</span>
                      </div>
                    </td>
                  </tr>`;
              })
              .join("")}
          </tbody>
        </table>`;
    }

    // --- Col 3: 12x12 Head Gate Matrix + 12x5 Grade Spectrum ---
    renderMicroGeoSvg(activeRes, state.microArm);
  }

  function renderMicroGeoSvg(res, arm) {
    const svg = $("#micro-geo-svg");
    if (!svg || !res) return;
    const W = 430, H = 296;
    const top8Set = new Set((state.health?.top8_ind_heads?.[arm] || []).map((h) => `${h.layer}:${h.head}`));

    let s = "";
    const cell = 17, gx0 = 26, gy0 = 26;
    const hasGates = Boolean(res.head_gates);

    if (hasGates) {
      s += `<text x="${gx0 + 6 * cell}" y="14" text-anchor="middle" font-size="10.5" font-weight="750" fill="#181a1f">12×12 Live Gates g(xₜ) (★ = Top-8 Ind)</text>`;
      for (let h = 0; h < 12; h++) {
        s += `<text x="${gx0 + h * cell + cell / 2}" y="${gy0 + 12 * cell + 12}" text-anchor="middle" font-size="8.5" font-family="JetBrains Mono,monospace" fill="#767d8d">${h}</text>`;
      }
      for (let l = 0; l < 12; l++) {
        s += `<text x="${gx0 - 5}" y="${gy0 + l * cell + 12}" text-anchor="end" font-size="8.5" font-family="JetBrains Mono,monospace" fill="#4b5262">L${l}</text>`;
        for (let h = 0; h < 12; h++) {
          const g = res.head_gates[l][h];
          const x = gx0 + h * cell, y = gy0 + l * cell;
          const isInd = top8Set.has(`${l}:${h}`);
          s += `<rect x="${x + 1}" y="${y + 1}" width="${cell - 2}" height="${cell - 2}" rx="3" fill="${gateHeatCell(g)}" stroke="${isInd ? "#c97a16" : "rgba(0,0,0,0.06)"}" stroke-width="${isInd ? 1.8 : 0.6}"><title>L${l} H${h}${isInd ? " (Top-8 Ind)" : ""}: g(xₜ) = ${g.toFixed(3)}</title></rect>`;
          if (isInd) {
            s += `<circle cx="${x + cell / 2}" cy="${y + cell / 2}" r="2.2" fill="#c97a16" pointer-events="none"/>`;
          }
        }
      }
      // Mini colorbar
      s += `<text x="${gx0}" y="${H - 18}" font-size="9" font-weight="700" fill="#2563eb">0.32 Copy</text>`;
      s += `<text x="${gx0 + 12 * cell}" y="${H - 18}" text-anchor="end" font-size="9" font-weight="700" fill="#d94f34">0.70 Compose</text>`;
    } else {
      s += `<rect x="${gx0}" y="${gy0}" width="${12 * cell}" height="${12 * cell}" rx="8" fill="#f1efe9" stroke="#e3e0d6"/>`;
      s += `<text x="${gx0 + 6 * cell}" y="${gy0 + 6 * cell - 4}" text-anchor="middle" font-size="11" font-weight="700" fill="#5b6476">std-swiglu (No Gate)</text>`;
      s += `<text x="${gx0 + 6 * cell}" y="${gy0 + 6 * cell + 13}" text-anchor="middle" font-size="9.5" fill="#767d8d">Standard MHA always uses linear Cₜ</text>`;
    }

    // Right side: 12-layer stacked G0..G4 Clifford Grade Spectrum
    const bx0 = 256, bw = 158;
    s += `<text x="${bx0 + bw / 2}" y="14" text-anchor="middle" font-size="10.5" font-weight="750" fill="#181a1f">Query Grades G0..G4</text>`;
    for (let l = 0; l < 12; l++) {
      const y = gy0 + l * cell + 2;
      const bh = cell - 4;
      let cx = bx0;
      const ge = res.grades_by_layer[l] || [0.2, 0.2, 0.2, 0.2, 0.2];
      ge.forEach((frac, gi) => {
        const w = Math.max(0.5, frac * bw);
        s += `<rect x="${cx.toFixed(1)}" y="${y}" width="${w.toFixed(1)}" height="${bh}" fill="${GRADE_COLORS[gi]}"><title>L${l} ${GRADE_LABELS[gi]} = ${(frac * 100).toFixed(1)}%</title></rect>`;
        cx += w;
      });
    }
    // Grade legend
    let lx = bx0;
    GRADE_LABELS.forEach((gl, gi) => {
      s += `<rect x="${lx}" y="${gy0 + 12 * cell + 8}" width="8" height="8" rx="2" fill="${GRADE_COLORS[gi]}"/>`;
      s += `<text x="${lx + 11}" y="${gy0 + 12 * cell + 15}" font-size="9" font-family="JetBrains Mono,monospace" font-weight="700" fill="#4b5262">${gl}</text>`;
      lx += 32;
    });
    s += `<text x="${bx0}" y="${H - 18}" font-size="9" fill="#767d8d">L0 G0 = ${((res.grades_by_layer?.[0]?.[0] || 0) * 100).toFixed(1)}% · L11 G0 = ${((res.grades_by_layer?.[11]?.[0] || 0) * 100).toFixed(1)}%</text>`;

    svg.innerHTML = s;
  }

  async function selectToken(arm, pos, isSurgeried) {
    state.selArm = arm;
    state.selPos = pos;
    state.selSurgeried = Boolean(isSurgeried);
    state.microArm = arm;
    if (arm !== "std-swiglu") {
      state.oscArm = arm;
      $$("#osc-arm-seg .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.oscArm === state.oscArm));
    }
    renderPromptDisagreement();
    renderModelsGrid();
    renderOscilloscope();
    await fetchStepMicroscope();
  }

  // ---- Wire Controls ----
  function wireUI() {
    $("#run-btn").addEventListener("click", () => {
      state.forkedFrom = null;
      state.originalPrompt = $("#prompt-input").value;
      runGenerate();
    });

    $("#prompt-input").addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
        e.preventDefault();
        state.forkedFrom = null;
        state.originalPrompt = $("#prompt-input").value;
        runGenerate();
      }
    });

    $("#fork-reset-btn").addEventListener("click", () => {
      state.forkedFrom = null;
      $("#prompt-input").value = state.originalPrompt;
      runGenerate();
    });

    $$("#mode-seg .seg-btn").forEach((b) =>
      b.addEventListener("click", () => {
        state.mode = b.dataset.mode;
        $$("#mode-seg .seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.mode === state.mode));
        $("#spine-select").style.display = state.mode === "lockstep" ? "inline-block" : "none";
        runGenerate(state.forkedFrom?.promptIds || null);
      })
    );

    $("#spine-select").addEventListener("change", (e) => {
      state.spineArm = e.target.value;
      runGenerate(state.forkedFrom?.promptIds || null);
    });

    $$("#len-seg .seg-btn").forEach((b) =>
      b.addEventListener("click", () => {
        state.maxNew = Number(b.dataset.len);
        $$("#len-seg .seg-btn").forEach((x) => x.classList.toggle("active", Number(x.dataset.len) === state.maxNew));
        runGenerate(state.forkedFrom?.promptIds || null);
      })
    );

    $$("#temp-seg .seg-btn").forEach((b) =>
      b.addEventListener("click", () => {
        state.temperature = Number(b.dataset.temp);
        $$("#temp-seg .seg-btn").forEach((x) => x.classList.toggle("active", Number(x.dataset.temp) === state.temperature));
        runGenerate(state.forkedFrom?.promptIds || null);
      })
    );

    $("#seed-input").addEventListener("change", (e) => {
      state.seed = Number(e.target.value) || 42;
      if (state.temperature > 0) runGenerate(state.forkedFrom?.promptIds || null);
    });

    $$("#overlay-seg .seg-btn").forEach((b) =>
      b.addEventListener("click", () => {
        state.overlay = b.dataset.overlay;
        $$("#overlay-seg .seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.overlay === state.overlay));
        renderModelsGrid();
      })
    );

    // Surgery pills
    $$("[data-surg]").forEach((b) =>
      b.addEventListener("click", () => {
        state.surgeryPreset = b.dataset.surg;
        $$("[data-surg]").forEach((x) => x.classList.toggle("active", x.dataset.surg === state.surgeryPreset));
        $("#custom-stage-row").style.display = state.surgeryPreset === "custom" ? "flex" : "none";
        runGenerate(state.forkedFrom?.promptIds || null);
      })
    );

    $("#surg-target").addEventListener("change", (e) => {
      state.surgeryTarget = e.target.value;
      if (state.surgeryPreset !== "none") runGenerate(state.forkedFrom?.promptIds || null);
    });

    $("#compare-surg").addEventListener("change", (e) => {
      state.compareSurgery = e.target.checked;
      if (state.surgeryPreset !== "none") runGenerate(state.forkedFrom?.promptIds || null);
    });

    ["s1", "s2", "s3"].forEach((sk) => {
      $(`#${sk}-op`).addEventListener("change", (e) => {
        state.customStages[sk] = e.target.value;
        if (state.surgeryPreset === "custom") runGenerate(state.forkedFrom?.promptIds || null);
      });
    });

    $("#custom-top8").addEventListener("change", (e) => {
      state.customTop8 = e.target.checked;
      if (state.surgeryPreset === "custom") runGenerate(state.forkedFrom?.promptIds || null);
    });

    $$("#osc-arm-seg .seg-btn").forEach((b) =>
      b.addEventListener("click", () => {
        state.oscArm = b.dataset.oscArm;
        $$("#osc-arm-seg .seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.oscArm === state.oscArm));
        renderOscilloscope();
      })
    );

    $("#osc-show-surg").addEventListener("change", (e) => {
      state.oscShowSurg = e.target.checked;
      renderOscilloscope();
    });

    $$("#micro-arm-seg .seg-btn").forEach((b) =>
      b.addEventListener("click", () => {
        state.microArm = b.dataset.microArm;
        renderMicroscope();
      })
    );
  }

  document.addEventListener("DOMContentLoaded", () => {
    wireUI();
    initHealth();
  });
})();
