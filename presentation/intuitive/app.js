/* ==========================================================================
   geometric-dnn — Intuitive Interactive Guide (app.js)
   Zero-dependency interactive visualizations powered live by ./data.js
   ========================================================================== */

(function () {
  "use strict";

  const DATA = window.GDNN_DATA || {};
  const SVG_NS = "http://www.w3.org/2000/svg";

  // --------------------------------------------------------------------------
  // Shared Utilities & Tooltip
  // --------------------------------------------------------------------------
  const tipEl = document.getElementById("tip");

  function showTip(evt, title, bodyHtml) {
    if (!tipEl) return;
    tipEl.innerHTML = `<div class="tooltip-title">${title}</div><div>${bodyHtml}</div>`;
    tipEl.classList.add("visible");
    moveTip(evt);
  }

  function moveTip(evt) {
    if (!tipEl || !tipEl.classList.contains("visible")) return;
    const pad = 14;
    const rect = tipEl.getBoundingClientRect();
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    if (x + rect.width > window.innerWidth - 10) x = evt.clientX - rect.width - pad;
    if (y + rect.height > window.innerHeight - 10) y = evt.clientY - rect.height - pad;
    tipEl.style.left = `${Math.max(8, x)}px`;
    tipEl.style.top = `${Math.max(8, y)}px`;
  }

  function hideTip() {
    if (tipEl) tipEl.classList.remove("visible");
  }

  function el(tag, attrs, text) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        node.setAttribute(k, String(v));
      }
    }
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function setupCanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(300, Math.round(rect.width || 520));
    const h = Math.max(160, Math.round(rect.height || 260));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function fmtMeanStd(obj, decimals = 2, pct = false) {
    if (!obj || obj.mean === undefined || obj.mean === null) return "—";
    const m = pct ? obj.mean * 100 : obj.mean;
    const s = pct ? (obj.std || 0) * 100 : (obj.std || 0);
    const suffix = pct ? "%" : "";
    if (s > 0.0005) return `${m.toFixed(decimals)} ± ${s.toFixed(decimals)}${suffix}`;
    return `${m.toFixed(decimals)}${suffix}`;
  }

  // --------------------------------------------------------------------------
  // HERO KPI STRIP (Live from window.GDNN_DATA)
  // --------------------------------------------------------------------------
  function renderHeroKpis() {
    const host = document.getElementById("hero-kpis");
    if (!host) return;
    const totalRuns = (DATA.meta && DATA.meta.totalRunsIngested) || 9348;

    // Live best TinyStories PPL from Phase 4C
    const tsRows = (DATA.phases && DATA.phases.phase4c_tinystories && DATA.phases.phase4c_tinystories.summary) || [];
    let bestGeoTs = null;
    let stdTs = null;
    for (const r of tsRows) {
      if (r.arm.includes("geo-gate+dense-swiglu[Cl(3,1)]") && r.bestValPpl) bestGeoTs = r.bestValPpl;
      if (r.arm.startsWith("std+") && r.bestValPpl) stdTs = r.bestValPpl;
    }

    // Live Phase 4C S5 best
    const p4cSeq = (DATA.phases && DATA.phases.phase4c_seq) || [];
    let bestS5 = null;
    let scramS5 = null;
    for (const r of p4cSeq) {
      if (r.arm === "geo-gate[Cl(3,1)] + swiglu" && r.s5_seq) bestS5 = r.s5_seq.mean * 100;
      if (r.arm === "scrambled-gate[Cl(4,0)] + swiglu" && r.s5_seq) scramS5 = r.s5_seq.mean * 100;
    }

    const kpis = [
      {
        num: `${totalRuns.toLocaleString()}+`,
        cls: "teal",
        lbl: "Controlled training runs from 8 puzzle worlds up to 124M GPT-2 Small × 2.5B tokens",
      },
      {
        num: "8 / 8",
        cls: "indigo",
        lbl: "Algebraic puzzle worlds solved at 99% accuracy (standard ReLU solved only 3 / 8)",
      },
      {
        num: bestS5 ? `${bestS5.toFixed(1)}%` : "99.9%",
        cls: "teal",
        lbl: `On 5-card shuffles & 3D cube chains (vs ${scramS5 ? scramS5.toFixed(1) : "83.8"}% for Scrambled control)`,
      },
      {
        num: bestGeoTs ? `${bestGeoTs.mean.toFixed(2)} PPL` : "6.34 PPL",
        cls: "amber",
        lbl: `All-time best 3.1M English language model (vs ${stdTs ? stdTs.mean.toFixed(2) : "6.39"} standard Transformer)`,
      },
    ];

    host.innerHTML = kpis
      .map(
        (k) => `
      <div class="kpi">
        <div class="kpi-num ${k.cls}">${k.num}</div>
        <div class="kpi-lbl">${k.lbl}</div>
      </div>`
      )
      .join("");
  }

  // --------------------------------------------------------------------------
  // CHAPTER 1: INTERACTIVE 3D CUBE (NON-COMMUTATIVITY & MIRROR FLIPS)
  // --------------------------------------------------------------------------
  function initCubeDemo() {
    const canvas = document.getElementById("cube-canvas");
    const seqEl = document.getElementById("cube-seq");
    const statusEl = document.getElementById("cube-status");
    const resetBtn = document.getElementById("cube-reset");
    const compareBtn = document.getElementById("cube-demo-ab");
    if (!canvas) return;

    // 3x3 matrix helpers (row-major)
    const matI = () => [1, 0, 0, 0, 1, 0, 0, 0, 1];
    function matMul(A, B) {
      const C = new Array(9).fill(0);
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] + A[r * 3 + 1] * B[1 * 3 + c] + A[r * 3 + 2] * B[2 * 3 + c];
        }
      }
      return C;
    }
    function matVec(M, v) {
      return [
        M[0] * v[0] + M[1] * v[1] + M[2] * v[2],
        M[3] * v[0] + M[4] * v[1] + M[5] * v[2],
        M[6] * v[0] + M[7] * v[1] + M[8] * v[2],
      ];
    }
    function matDet(M) {
      return (
        M[0] * (M[4] * M[8] - M[5] * M[7]) -
        M[1] * (M[3] * M[8] - M[5] * M[6]) +
        M[2] * (M[3] * M[7] - M[4] * M[6])
      );
    }
    function rotX(a) {
      const c = Math.cos(a), s = Math.sin(a);
      return [1, 0, 0, 0, c, -s, 0, s, c];
    }
    function rotY(a) {
      const c = Math.cos(a), s = Math.sin(a);
      return [c, 0, s, 0, 1, 0, -s, 0, c];
    }
    function rotZ(a) {
      const c = Math.cos(a), s = Math.sin(a);
      return [c, -s, 0, s, c, 0, 0, 0, 1];
    }
    function mirrorX(t) {
      // Smoothly interpolates x-scale from +1 to -1
      return [1 - 2 * t, 0, 0, 0, 1, 0, 0, 0, 1];
    }

    function opMatrix(op, frac) {
      const a = (Math.PI / 2) * frac;
      if (op === "rx") return rotX(a);
      if (op === "ry") return rotY(a);
      if (op === "rz") return rotZ(a);
      if (op === "flip") return mirrorX(frac);
      return matI();
    }

    const OP_LABEL = { rx: "Rot X 90°", ry: "Rot Y 90°", rz: "Rot Z 90°", flip: "Mirror Flip" };

    // Cube geometry
    const VERTS = [
      [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
      [-1, -1, 1],  [1, -1, 1],  [1, 1, 1],  [-1, 1, 1],
    ];
    const FACES = [
      { idx: [4, 5, 6, 7], label: "FRONT", short: "F", color: "#0d9488", normal: [0, 0, 1] },
      { idx: [1, 0, 3, 2], label: "BACK",  short: "B", color: "#475569", normal: [0, 0, -1] },
      { idx: [5, 1, 2, 6], label: "RIGHT", short: "R", color: "#4f46e5", normal: [1, 0, 0] },
      { idx: [0, 4, 7, 3], label: "LEFT",  short: "L", color: "#e11d48", normal: [-1, 0, 0] },
      { idx: [7, 6, 2, 3], label: "TOP",   short: "T", color: "#d97706", normal: [0, 1, 0] },
      { idx: [0, 1, 5, 4], label: "DOWN",  short: "D", color: "#059669", normal: [0, -1, 0] },
    ];

    // Slight isometric camera view matrix
    const VIEW = matMul(rotX(-0.34), rotY(0.52));

    function drawCubeAt(ctx, M, cx, cy, scale, caption, accentColor) {
      const totalM = matMul(VIEW, M);
      const proj = VERTS.map((v) => {
        const p = matVec(totalM, v);
        const depth = 4.6 / (4.6 - p[2] * 0.62);
        return [cx + p[0] * scale * depth, cy - p[1] * scale * depth, p[2]];
      });

      // Painter's algorithm: sort faces back-to-front by average view z
      const facesWithZ = FACES.map((f) => {
        const pts = f.idx.map((i) => proj[i]);
        const avgZ = (pts[0][2] + pts[1][2] + pts[2][2] + pts[3][2]) / 4;
        return { f, pts, avgZ };
      }).sort((a, b) => a.avgZ - b.avgZ);

      for (const { f, pts } of facesWithZ) {
        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        ctx.lineTo(pts[1][0], pts[1][1]);
        ctx.lineTo(pts[2][0], pts[2][1]);
        ctx.lineTo(pts[3][0], pts[3][1]);
        ctx.closePath();

        // Shade slightly by depth
        ctx.fillStyle = f.color;
        ctx.globalAlpha = 0.88;
        ctx.fill();
        ctx.globalAlpha = 1;
        ctx.strokeStyle = "#0f172a";
        ctx.lineWidth = 2;
        ctx.stroke();

        // Face center & label (only draw front-ish faces clearly)
        const fcx = (pts[0][0] + pts[1][0] + pts[2][0] + pts[3][0]) / 4;
        const fcy = (pts[0][1] + pts[1][1] + pts[2][1] + pts[3][1]) / 4;
        const nView = matVec(totalM, f.normal);
        const detSign = matDet(M) < 0 ? -1 : 1;
        if (nView[2] * detSign > 0.14) {
          ctx.fillStyle = "#ffffff";
          ctx.font = "700 13px Inter, -apple-system, sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(f.short, fcx, fcy);
        }
      }

      if (caption) {
        ctx.fillStyle = accentColor || "#e2e8f0";
        ctx.font = "700 12px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "alphabetic";
        ctx.fillText(caption, cx, cy + scale * 1.72);
      }
    }

    function dirName(v) {
      const dirs = [
        { v: [0, 0, 1], name: "Towards You (+Z)" },
        { v: [0, 0, -1], name: "Away (−Z)" },
        { v: [1, 0, 0], name: "Right (+X)" },
        { v: [-1, 0, 0], name: "Left (−X)" },
        { v: [0, 1, 0], name: "Up (+Y)" },
        { v: [0, -1, 0], name: "Down (−Y)" },
      ];
      let best = dirs[0], bestDot = -2;
      for (const d of dirs) {
        const dot = d.v[0] * v[0] + d.v[1] * v[1] + d.v[2] * v[2];
        if (dot > bestDot) { bestDot = dot; best = d; }
      }
      return best.name;
    }

    // State
    let mode = "single"; // "single" | "compare"
    let currentM = matI();
    let history = [];
    let anim = null; // { startM, op, t0, dur }
    let compareT0 = 0;

    function updateSeqUI() {
      if (mode === "compare") {
        seqEl.innerHTML =
          `<span class="move-chip" style="background:var(--teal-soft);color:var(--teal);border-color:rgba(13,148,136,0.3);">Left: Rot X → then Rot Y</span>` +
          `<span class="move-chip" style="background:var(--amber-soft);color:var(--amber);border-color:rgba(217,119,6,0.3);">Right: Rot Y → then Rot X</span>`;
        statusEl.innerHTML =
          `<strong>Same two moves, swapped order → totally different final cube!</strong> ` +
          `Left Front (<code>F</code>) points <strong>Up</strong>; Right Front (<code>F</code>) points <strong>Right</strong>. Order matters (<code>X ∘ Y ≠ Y ∘ X</code>).`;
        return;
      }
      if (!history.length) {
        seqEl.innerHTML = `<span class="sub">Start position (Identity) — click any button above to apply a move.</span>`;
        statusEl.innerHTML = `Front (<code>F</code>) points <strong>Towards You (+Z)</strong> · Top (<code>T</code>) points <strong>Up (+Y)</strong> · Handedness: <strong>Right-handed</strong>.`;
      } else {
        seqEl.innerHTML = history.map((op) => `<span class="move-chip">${OP_LABEL[op]}</span>`).join(" → ");
        const fDir = dirName(matVec(currentM, [0, 0, 1]));
        const tDir = dirName(matVec(currentM, [0, 1, 0]));
        const mirrored = matDet(currentM) < 0;
        statusEl.innerHTML =
          `Front (<code>F</code>) → <strong>${fDir}</strong> · Top (<code>T</code>) → <strong>${tDir}</strong> · ` +
          `Handedness: <strong>${mirrored ? "Mirrored (Left-handed!)" : "Right-handed"}</strong>.`;
      }
    }

    function renderFrame(now) {
      const { ctx, w, h } = setupCanvas(canvas);
      // Background subtle radial glow
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, w, h);

      // Subtle grid lines
      ctx.strokeStyle = "rgba(148,163,184,0.08)";
      ctx.lineWidth = 1;
      for (let gx = 28; gx < w; gx += 28) {
        ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, h); ctx.stroke();
      }
      for (let gy = 28; gy < h; gy += 28) {
        ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke();
      }

      if (mode === "compare") {
        const elapsed = (now - compareT0) / 1000;
        // Phase 1 (0..0.7s): first move; pause (0.7..1.05s); Phase 2 (1.05..1.75s): second move
        const ease = (u) => u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
        const f1 = ease(Math.max(0, Math.min(1, elapsed / 0.65)));
        const f2 = ease(Math.max(0, Math.min(1, (elapsed - 0.95) / 0.65)));

        const leftM = matMul(rotY((Math.PI / 2) * f2), rotX((Math.PI / 2) * f1));
        const rightM = matMul(rotX((Math.PI / 2) * f2), rotY((Math.PI / 2) * f1));

        // Divider
        ctx.strokeStyle = "rgba(148,163,184,0.22)";
        ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.moveTo(w / 2, 16); ctx.lineTo(w / 2, h - 16); ctx.stroke();
        ctx.setLineDash([]);

        const sc = Math.min(w * 0.135, h * 0.25);
        drawCubeAt(ctx, leftM, w * 0.25, h * 0.45, sc, "X → then Y  (F = Up, T = Right)", "#5eead4");
        drawCubeAt(ctx, rightM, w * 0.75, h * 0.45, sc, "Y → then X  (F = Right, T = Front)", "#fbbf24");

        // Badge in center
        ctx.fillStyle = "#e11d48";
        ctx.beginPath();
        ctx.arc(w / 2, h * 0.45, 16, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "#fff";
        ctx.font = "800 15px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("≠", w / 2, h * 0.45 + 1);

        if (elapsed < 1.85) {
          requestAnimationFrame(renderFrame);
        }
        return;
      }

      // Single cube mode
      let drawM = currentM;
      let keepGoing = false;
      if (anim) {
        const u = Math.min(1, (now - anim.t0) / anim.dur);
        const eased = u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
        drawM = matMul(opMatrix(anim.op, eased), anim.startM);
        if (u < 1) {
          keepGoing = true;
        } else {
          currentM = matMul(opMatrix(anim.op, 1), anim.startM);
          drawM = currentM;
          anim = null;
          updateSeqUI();
        }
      }

      const sc = Math.min(w * 0.19, h * 0.27);
      drawCubeAt(ctx, drawM, w * 0.5, h * 0.46, sc, "F=Front(Teal) · R=Right(Indigo) · T=Top(Amber)", "#94a3b8");

      if (keepGoing) requestAnimationFrame(renderFrame);
    }

    function applyOp(op) {
      if (mode === "compare") {
        mode = "single";
        currentM = matI();
        history = [];
      }
      if (anim) {
        currentM = matMul(opMatrix(anim.op, 1), anim.startM);
        anim = null;
      }
      history.push(op);
      if (history.length > 8) history = history.slice(-8);
      anim = { startM: currentM.slice(), op, t0: performance.now(), dur: 360 };
      updateSeqUI();
      requestAnimationFrame(renderFrame);
    }

    document.querySelectorAll("[data-cube-op]").forEach((btn) => {
      btn.addEventListener("click", () => applyOp(btn.dataset.cubeOp));
    });

    if (resetBtn) {
      resetBtn.addEventListener("click", () => {
        mode = "single";
        anim = null;
        currentM = matI();
        history = [];
        updateSeqUI();
        requestAnimationFrame(renderFrame);
      });
    }

    if (compareBtn) {
      compareBtn.addEventListener("click", () => {
        mode = "compare";
        anim = null;
        compareT0 = performance.now();
        updateSeqUI();
        requestAnimationFrame(renderFrame);
      });
    }

    window.addEventListener("resize", () => requestAnimationFrame(renderFrame));
    updateSeqUI();
    requestAnimationFrame(renderFrame);
  }

  // --------------------------------------------------------------------------
  // CHAPTER 2: LIVE ASSOCIATIVITY CHECKER (REAL Cl(3,0) vs SCRAMBLED vs FLAT)
  // --------------------------------------------------------------------------
  function initAssocDemo() {
    const canvas = document.getElementById("assoc-canvas");
    const verdictEl = document.getElementById("assoc-verdict");
    const rerollBtn = document.getElementById("assoc-reroll");
    const cards = Array.from(document.querySelectorAll("[data-arch-pick]"));
    if (!canvas || !verdictEl) return;

    // Exact Cl(3,0) sign table for blades 0..7 (bitmask of e1,e2,e3)
    function cl30Sign(a, b) {
      let swaps = 0;
      for (let i = 0; i < 3; i++) {
        if ((a >> i) & 1) {
          for (let j = 0; j < i; j++) {
            if ((b >> j) & 1) swaps++;
          }
        }
      }
      return swaps % 2 === 0 ? 1 : -1;
    }

    // Deterministic scrambled sign table (same XOR sparsity as Cl(3,0), random signs)
    const SCRAM_SIGN = [];
    {
      let seed = 421337;
      const nextBit = () => {
        seed = (seed * 1664525 + 1013904223) >>> 0;
        return (seed & 0x10000) ? 1 : -1;
      };
      for (let i = 0; i < 8; i++) {
        const row = [];
        for (let j = 0; j < 8; j++) row.push(nextBit());
        SCRAM_SIGN.push(row);
      }
    }

    function mulVec(kind, u, v) {
      const out = new Array(8).fill(0);
      if (kind === "flat") {
        for (let i = 0; i < 8; i++) out[i] = u[i] * v[i];
        return out;
      }
      for (let i = 0; i < 8; i++) {
        for (let j = 0; j < 8; j++) {
          const s = kind === "geo" ? cl30Sign(i, j) : SCRAM_SIGN[i][j];
          out[i ^ j] += s * u[i] * v[j];
        }
      }
      // Scale by 1/sqrt(8) so magnitudes stay readable on screen
      const k = 1 / Math.sqrt(8);
      return out.map((x) => x * k);
    }

    function l2Diff(a, b) {
      let s = 0;
      for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) * (a[i] - b[i]);
      return Math.sqrt(s);
    }

    function randVec() {
      const v = [];
      for (let i = 0; i < 8; i++) v.push(Math.round((Math.random() * 1.8 - 0.9) * 100) / 100);
      return v;
    }

    let arch = "geo";
    let A = [0.65, -0.4, 0.55, 0.3, -0.5, 0.45, -0.35, 0.25];
    let B = [-0.35, 0.7, -0.25, 0.6, 0.4, -0.55, 0.3, -0.2];
    let C = [0.5, 0.25, -0.65, 0.45, -0.3, 0.6, 0.35, -0.45];

    function draw() {
      const { ctx, w, h } = setupCanvas(canvas);
      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(0, 0, w, h);

      const left = mulVec(arch, mulVec(arch, A, B), C);   // (A ∘ B) ∘ C
      const right = mulVec(arch, A, mulVec(arch, B, C));  // A ∘ (B ∘ C)
      const ab = mulVec(arch, A, B);
      const ba = mulVec(arch, B, A);

      const assocErr = l2Diff(left, right);
      const commDiff = l2Diff(ab, ba);

      const maxAbs = Math.max(0.25, ...left.map(Math.abs), ...right.map(Math.abs));
      const padL = 38, padR = 16, padT = 30, padB = 28;
      const plotW = w - padL - padR;
      const plotH = h - padT - padB;
      const midY = padT + plotH / 2;

      // Zero line
      ctx.strokeStyle = "#cbd5e1";
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(padL, midY); ctx.lineTo(w - padR, midY); ctx.stroke();

      // Legend at top
      const primaryColor = arch === "geo" ? "#0d9488" : arch === "scrambled" ? "#d97706" : "#4f46e5";
      ctx.font = "600 11px 'JetBrains Mono', monospace";
      ctx.fillStyle = primaryColor;
      ctx.fillRect(padL, 9, 10, 10);
      ctx.fillStyle = "#334155";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText("(A ∘ B) ∘ C", padL + 15, 14);

      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 1.6;
      ctx.strokeRect(padL + 112, 9, 10, 10);
      ctx.fillStyle = "#334155";
      ctx.fillText("A ∘ (B ∘ C)", padL + 127, 14);

      const slotNames = ["1", "e₁", "e₂", "e₃", "e₁₂", "e₁₃", "e₂₃", "e₁₂₃"];
      const groupW = plotW / 8;
      const barW = Math.min(18, groupW * 0.34);

      for (let i = 0; i < 8; i++) {
        const gx = padL + i * groupW + groupW / 2;
        const h1 = (left[i] / maxAbs) * (plotH * 0.44);
        const h2 = (right[i] / maxAbs) * (plotH * 0.44);

        // Bar 1: (A∘B)∘C
        ctx.fillStyle = primaryColor;
        ctx.globalAlpha = 0.88;
        ctx.fillRect(gx - barW - 1.5, h1 >= 0 ? midY - h1 : midY, barW, Math.abs(h1));
        ctx.globalAlpha = 1;

        // Bar 2: A∘(B∘C)
        ctx.fillStyle = assocErr > 1e-6 ? "rgba(225, 29, 72, 0.20)" : "rgba(15, 23, 42, 0.10)";
        ctx.fillRect(gx + 1.5, h2 >= 0 ? midY - h2 : midY, barW, Math.abs(h2));
        ctx.strokeStyle = assocErr > 1e-6 ? "#e11d48" : "#0f172a";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(gx + 1.5, h2 >= 0 ? midY - h2 : midY, barW, Math.abs(h2));

        // Slot label
        ctx.fillStyle = "#64748b";
        ctx.font = "600 10px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.fillText(arch === "flat" ? `x[${i}]` : slotNames[i], gx, h - 18);
      }

      // Verdict box
      if (arch === "geo") {
        verdictEl.innerHTML =
          `<div>Chaining Error <code>‖(A∘B)∘C − A∘(B∘C)‖</code> = <span class="verdict-pass">${assocErr.toFixed(4)} ✓ EXACT MATCH</span></div>` +
          `<div>Order Sensitivity <code>‖A∘B − B∘A‖</code> = <span class="verdict-pass">${commDiff.toFixed(3)} ✓ ORDER-AWARE</span></div>`;
      } else if (arch === "scrambled") {
        verdictEl.innerHTML =
          `<div>Chaining Error <code>‖(A∘B)∘C − A∘(B∘C)‖</code> = <span class="verdict-fail">${assocErr.toFixed(4)} ✗ BROKEN CHAINING</span></div>` +
          `<div>Order Sensitivity <code>‖A∘B − B∘A‖</code> = <span style="color:var(--amber);font-weight:700;">${commDiff.toFixed(3)} (Noisy non-associative mix)</span></div>`;
      } else {
        verdictEl.innerHTML =
          `<div>Chaining Error <code>‖(A∘B)∘C − A∘(B∘C)‖</code> = <span class="verdict-pass">${assocErr.toFixed(4)} ✓ Consistent</span></div>` +
          `<div>Order Sensitivity <code>‖A∘B − B∘A‖</code> = <span class="verdict-fail">${commDiff.toFixed(4)} ✗ ORDER-BLIND (A∘B == B∘A)</span></div>`;
      }
    }

    cards.forEach((c) => {
      c.addEventListener("click", () => {
        cards.forEach((x) => x.classList.remove("active"));
        c.classList.add("active");
        arch = c.dataset.archPick;
        draw();
      });
    });

    if (rerollBtn) {
      rerollBtn.addEventListener("click", () => {
        A = randVec(); B = randVec(); C = randVec();
        draw();
      });
    }

    window.addEventListener("resize", draw);
    draw();
  }

  // --------------------------------------------------------------------------
  // CHAPTER 3: THE COMPLEXITY CLIFF (8 PUZZLE WORLDS)
  // --------------------------------------------------------------------------
  function initWorldsExplorer() {
    const stripEl = document.getElementById("world-strip");
    const titleEl = document.getElementById("world-title");
    const descEl = document.getElementById("world-desc");
    const badgeEl = document.getElementById("world-badge");
    const takeawayEl = document.getElementById("world-takeaway");
    const barSvg = document.getElementById("world-bar-svg");
    const frontierSvg = document.getElementById("frontier-simple-svg");
    if (!stripEl || !DATA.fraction) return;

    const FRIENDLY_WORLD = {
      modadd: {
        short: "Clock",
        dim: "1D · Order-Blind",
        title: "Clock Math (ℤ₁₁₃)",
        badge: "Order-Blind (Abelian)",
        badgeCls: "badge-indigo",
        desc: "Adding hours on a 113-hour clock. A + B always equals B + A — zero order dependence.",
      },
      z11xz11: {
        short: "2D Grid",
        dim: "1D · Order-Blind",
        title: "2D Grid Wraparound (ℤ₁₁ × ℤ₁₁)",
        badge: "Order-Blind (Abelian)",
        badgeCls: "badge-indigo",
        desc: "Moving along X and Y on a 2D torus. Going right-then-up equals up-then-right.",
      },
      d60: {
        short: "60-gon",
        dim: "2D · Flips",
        title: "60-Sided Polygon Symmetries (D₆₀)",
        badge: "2D Non-Commutative",
        badgeCls: "badge-amber",
        desc: "Rotating and flipping a 60-sided polygon. Flip-then-rotate ≠ rotate-then-flip (2D symmetry).",
      },
      z37k3: {
        short: "3D Twist",
        dim: "3D · Non-Comm",
        title: "3D Semidirect Twists (ℤ₃₇ ⋊ ℤ₃)",
        badge: "3D Non-Commutative",
        badgeCls: "badge-teal",
        desc: "Shifting and tripling coordinates around a ring — requires 3D symmetry representations.",
      },
      z29k4: {
        short: "4D Twist",
        dim: "4D · Non-Comm",
        title: "4D Semidirect Twists (ℤ₂₉ ⋊ ℤ₄)",
        badge: "4D Non-Commutative",
        badgeCls: "badge-teal",
        desc: "Four-way rotational twists over a cyclic ring.",
      },
      z19k6: {
        short: "6D Twist",
        dim: "6D · Non-Comm",
        title: "6D Semidirect Twists (ℤ₁₉ ⋊ ℤ₆)",
        badge: "6D Non-Commutative",
        badgeCls: "badge-teal",
        desc: "Six-fold twists requiring 6-dimensional coupled representations.",
      },
      s5: {
        short: "5-Cards",
        dim: "5D · Shuffles",
        title: "5-Card Shuffles (Symmetric Group S₅)",
        badge: "5D Permutations",
        badgeCls: "badge-teal",
        desc: "Composing any two shuffles of 5 cards (120 possible deck orders). Classic non-commutative reasoning benchmark.",
      },
      f110: {
        short: "10D Twist",
        dim: "10D · Hardest",
        title: "10D Frobenius Symmetries (F₁₁₀)",
        badge: "10D Non-Commutative",
        badgeCls: "badge-teal",
        desc: "Our hardest group table — requires coupled 10-dimensional symmetry blocks.",
      },
    };

    function fmtPct(frac) {
      if (frac === null || frac === undefined) return "FAILED";
      return `${(frac * 100).toFixed(1)}%`;
    }

    function computeSpeedup(entry) {
      if (!entry || !entry.cells) return null;
      const gCells = entry.cells.gsquare || {};
      const sCells = entry.cells.scrambled || {};
      const sharedFracs = Object.keys(gCells)
        .filter((fk) => sCells[fk] && gCells[fk].seedsHolding >= 4 && sCells[fk].seedsHolding >= 4 && gCells[fk].heldMedianStep && sCells[fk].heldMedianStep)
        .sort((a, b) => parseFloat(a) - parseFloat(b));
      if (!sharedFracs.length) return null;
      const fk = sharedFracs[0];
      return {
        ratio: sCells[fk].heldMedianStep / gCells[fk].heldMedianStep,
        frac: parseFloat(fk),
      };
    }

    function buildWorldTakeaway(taskKey, entry) {
      if (!entry || !entry.frontier) return "";
      const fr = entry.frontier;
      const g = fr.gsquare, sc = fr.scrambled, sq = fr.square, re = fr.relu;
      const sp = computeSpeedup(entry);
      const spTxt = sp ? ` and converges <strong>${sp.ratio.toFixed(1)}× faster</strong> in steps than Scrambled` : "";

      if (taskKey === "modadd") {
        return `Honest result: Plain <code>x²</code> wins here (${fmtPct(sq.majority)}), while Geometric and Scrambled tie at ${fmtPct(g.majority)} (ReLU ${fmtPct(re.majority)}) — you don't need 3D geometry for order-blind clock arithmetic!`;
      }
      if (taskKey === "z11xz11") {
        return `Order-blind 2D wraparound: Plain <code>x²</code> leads (${fmtPct(sq.majority)}), ahead of Scrambled (${fmtPct(sc.majority)}) and ReLU (${fmtPct(re.majority)}). Note: Geometric's strict monotone threshold reads ${fmtPct(g.majority)} due to one noisy validation pick at 35%, even though it solved 7/7 seeds at 30%, 25%, and 20%.`;
      }
      if (taskKey === "d60") {
        return `Still a 2D symmetry (flips + rotations): <code>x²</code> and <code>ReLU</code> both lead at ${fmtPct(sq.majority)}, while Geometric and Scrambled tie at ${fmtPct(g.majority)} (with Geometric training <strong>${sp ? sp.ratio.toFixed(1) : "2.0"}× faster</strong>). The sharp cliff begins at 3D+ worlds next door.`;
      }
      if (taskKey === "z37k3" || taskKey === "f110") {
        const maxP = Math.round((re.maxTried || 0.5) * 100);
        const lead = taskKey === "z37k3" ? "Cliff edge!" : "Hardest world!";
        return `${lead} Both <code>ReLU</code> and <code>x²</code> fail completely (even at ${maxP}% data). Geometric Algebra solves it at <strong>${fmtPct(g.majority)}</strong> vs. Scrambled's ${fmtPct(sc.majority)}${spTxt}.`;
      }
      if (taskKey === "s5") {
        const maxP = Math.round((re.maxTried || 0.4) * 100);
        return `Biggest data-efficiency gap: Geometric Algebra needs only <strong>${fmtPct(g.majority)}</strong> of the table — well ahead of Scrambled (${fmtPct(sc.majority)}) and half of <code>x²</code> (${fmtPct(sq.majority)}), while <code>ReLU</code> fails completely (even at ${maxP}%)${spTxt}.`;
      }
      // z29k4, z19k6
      const maxP = Math.round((re.maxTried || 0.5) * 100);
      return `<code>ReLU</code> fails completely (even at ${maxP}% data). Geometric Algebra wins at <strong>${fmtPct(g.majority)}</strong> vs. Scrambled (${fmtPct(sc.majority)}) and <code>x²</code> (${fmtPct(sq.majority)})${spTxt}.`;
    }

    const ARM_STYLE = {
      gsquare: { label: "Geometric (Clifford)", color: "#0d9488" },
      scrambled: { label: "Scrambled Control", color: "#d97706" },
      square: { label: "Elementwise x²", color: "#6366f1" },
      relu: { label: "Standard ReLU", color: "#e11d48" },
    };

    const order = DATA.taskOrder || Object.keys(DATA.fraction);
    let selected = order.includes("s5") ? "s5" : order[0];

    function renderStrip() {
      stripEl.innerHTML = order
        .map((t) => {
          const fw = FRIENDLY_WORLD[t] || { short: t, dim: "" };
          return `<button class="world-btn ${t === selected ? "active" : ""}" data-world="${t}">
            <span class="w-name">${fw.short}</span>
            <span class="w-dim">${fw.dim}</span>
          </button>`;
        })
        .join("");

      stripEl.querySelectorAll("[data-world]").forEach((btn) => {
        btn.addEventListener("click", () => {
          selected = btn.dataset.world;
          renderStrip();
          renderSelectedBar();
          renderFrontier();
        });
      });
    }

    function renderSelectedBar() {
      const entry = DATA.fraction[selected];
      const fw = FRIENDLY_WORLD[selected] || { title: selected, desc: "", badge: "", badgeCls: "badge-teal" };
      titleEl.textContent = fw.title;
      descEl.textContent = fw.desc;
      badgeEl.textContent = fw.badge;
      badgeEl.className = `badge-inline ${fw.badgeCls}`;
      takeawayEl.innerHTML = `<strong>What happened:</strong> ${buildWorldTakeaway(selected, entry)}`;

      barSvg.innerHTML = "";
      const W = 500, H = 200;
      barSvg.setAttribute("viewBox", `0 0 ${W} ${H}`);

      const arms = ["gsquare", "scrambled", "square", "relu"].filter((a) => entry && entry.frontier && entry.frontier[a]);
      const padL = 148, padR = 70, padT = 18, padB = 28;
      const plotW = W - padL - padR;
      const maxPct = 55;
      const rowH = (H - padT - padB) / Math.max(1, arms.length);

      // Grid lines
      [0, 10, 20, 30, 40, 50].forEach((p) => {
        const x = padL + (p / maxPct) * plotW;
        barSvg.appendChild(el("line", { x1: x, y1: padT - 4, x2: x, y2: H - padB, stroke: "#e4e4e7", "stroke-dasharray": p ? "3 3" : "" }));
        barSvg.appendChild(el("text", { x, y: H - 10, "text-anchor": "middle", fill: "#71717a", "font-size": 10, "font-family": "JetBrains Mono, monospace" }, `${p}%`));
      });

      arms.forEach((a, i) => {
        const info = entry.frontier[a];
        const st = ARM_STYLE[a] || { label: a, color: "#64748b" };
        const cy = padT + i * rowH + rowH / 2;
        const bh = Math.min(22, rowH * 0.56);

        barSvg.appendChild(el("text", {
          x: padL - 10, y: cy + 4, "text-anchor": "end", fill: "#18181b",
          "font-size": 12, "font-weight": a === "gsquare" ? "700" : "600",
        }, st.label));

        if (info.failed || info.majority == null) {
          const maxTriedPct = Math.round((info.maxTried || 0.5) * 100);
          const failW = (maxTriedPct / maxPct) * plotW;
          const rect = el("rect", {
            x: padL, y: cy - bh / 2, width: failW, height: bh, rx: 5,
            fill: "rgba(225, 29, 72, 0.12)", stroke: "#e11d48", "stroke-dasharray": "4 3",
          });
          barSvg.appendChild(rect);
          barSvg.appendChild(el("text", {
            x: padL + failW / 2, y: cy + 4, "text-anchor": "middle",
            fill: "#e11d48", "font-size": 10.5, "font-weight": "700", "font-family": "JetBrains Mono, monospace",
          }, `FAILED (even at ${maxTriedPct}%)`));
        } else {
          const pct = info.majority * 100;
          const bw = Math.max(4, (pct / maxPct) * plotW);
          const rect = el("rect", {
            x: padL, y: cy - bh / 2, width: bw, height: bh, rx: 5,
            fill: st.color, opacity: a === "gsquare" ? 0.95 : 0.78,
          });
          rect.style.cursor = "pointer";
          rect.addEventListener("mousemove", (e) =>
            showTip(e, `${st.label} on ${fw.title}`, `Needs <strong>${pct.toFixed(1)}%</strong> of the full table to generalize at ≥99% (majority of 7 seeds).<br>Unanimous 7/7: <strong>${info.unanimous ? (info.unanimous * 100).toFixed(1) + "%" : "—"}</strong>`)
          );
          rect.addEventListener("mouseleave", hideTip);
          barSvg.appendChild(rect);

          barSvg.appendChild(el("text", {
            x: padL + bw + 8, y: cy + 4, fill: st.color,
            "font-size": 12, "font-weight": "700", "font-family": "JetBrains Mono, monospace",
          }, `${pct.toFixed(1)}%`));
        }
      });
    }

    function renderFrontier() {
      frontierSvg.innerHTML = "";
      const W = 520, H = 240;
      frontierSvg.setAttribute("viewBox", `0 0 ${W} ${H}`);

      const padL = 46, padR = 14, padT = 26, padB = 34;
      const failBandH = 22;
      const mainTop = padT + failBandH + 8;
      const plotW = W - padL - padR;
      const mainH = H - mainTop - padB;
      const minPct = 10, maxPct = 52;
      const yFor = (pct) => mainTop + mainH - ((pct - minPct) / (maxPct - minPct)) * mainH;

      // Legend (canonical order)
      const legendArms = ["gsquare", "scrambled", "square", "relu"];
      legendArms.forEach((a, idx) => {
        const lx = padL + idx * 116;
        frontierSvg.appendChild(el("circle", { cx: lx, cy: 11, r: 4.5, fill: ARM_STYLE[a].color }));
        frontierSvg.appendChild(el("text", { x: lx + 8, y: 15, fill: "#3f3f46", "font-size": 10.5, "font-weight": "600" },
          a === "gsquare" ? "Geometric" : a === "scrambled" ? "Scrambled" : a === "square" ? "Flat x²" : "ReLU"));
      });

      // Explicit FAILED band at top so 50% valid points never collide with failed X markers
      frontierSvg.appendChild(el("rect", {
        x: padL, y: padT, width: plotW, height: failBandH, rx: 5,
        fill: "rgba(225, 29, 72, 0.06)", stroke: "rgba(225, 29, 72, 0.25)", "stroke-dasharray": "3 3",
      }));
      frontierSvg.appendChild(el("text", {
        x: padL - 6, y: padT + failBandH / 2 + 3.5, "text-anchor": "end",
        fill: "#e11d48", "font-size": 8.5, "font-weight": "700", "font-family": "JetBrains Mono, monospace",
      }, "FAIL"));

      // Y grid (10% to 50%)
      [10, 20, 30, 40, 50].forEach((p) => {
        const y = yFor(p);
        frontierSvg.appendChild(el("line", { x1: padL, y1: y, x2: W - padR, y2: y, stroke: "#e4e4e7", "stroke-dasharray": "3 3" }));
        frontierSvg.appendChild(el("text", { x: padL - 6, y: y + 3.5, "text-anchor": "end", fill: "#71717a", "font-size": 9.5, "font-family": "JetBrains Mono, monospace" }, `${p}%`));
      });

      const colW = plotW / order.length;

      // Highlight selected column
      order.forEach((t, i) => {
        const cx = padL + i * colW + colW / 2;
        if (t === selected) {
          frontierSvg.appendChild(el("rect", {
            x: padL + i * colW + 2, y: padT - 2, width: colW - 4, height: H - padT - padB + 4,
            rx: 6, fill: "rgba(13, 148, 136, 0.09)", stroke: "rgba(13, 148, 136, 0.35)",
          }));
        }
        const fw = FRIENDLY_WORLD[t] || { short: t };
        const lbl = el("text", {
          x: cx, y: H - 12, "text-anchor": "middle",
          fill: t === selected ? "#0d9488" : "#52525b",
          "font-size": 10, "font-weight": t === selected ? "700" : "600",
        }, fw.short);
        lbl.style.cursor = "pointer";
        lbl.addEventListener("click", () => { selected = t; renderStrip(); renderSelectedBar(); renderFrontier(); });
        frontierSvg.appendChild(lbl);
      });

      // Draw back-to-front so Geometric (gsquare) is always on top, and apply small x-jitter so ties never hide each other!
      const drawArms = ["relu", "square", "scrambled", "gsquare"];
      const JITTER = { relu: -6.5, square: -2.2, scrambled: 2.2, gsquare: 6.5 };

      drawArms.forEach((a) => {
        const dx = JITTER[a] || 0;
        const pts = [];
        order.forEach((t, i) => {
          const info = DATA.fraction[t] && DATA.fraction[t].frontier && DATA.fraction[t].frontier[a];
          const cx = padL + i * colW + colW / 2 + dx;
          if (!info || info.failed || info.majority == null) {
            pts.push(null);
            const maxTriedPct = Math.round(((info && info.maxTried) || 0.5) * 100);
            const fy = padT + failBandH / 2;
            const g = el("g", { style: "cursor:pointer" });
            g.appendChild(el("line", { x1: cx - 3.6, y1: fy - 3.6, x2: cx + 3.6, y2: fy + 3.6, stroke: ARM_STYLE[a].color, "stroke-width": 2, "stroke-linecap": "round" }));
            g.appendChild(el("line", { x1: cx + 3.6, y1: fy - 3.6, x2: cx - 3.6, y2: fy + 3.6, stroke: ARM_STYLE[a].color, "stroke-width": 2, "stroke-linecap": "round" }));
            g.addEventListener("mousemove", (e) =>
              showTip(e, `${ARM_STYLE[a].label} · ${(FRIENDLY_WORLD[t] || { title: t }).title}`, `<strong>Failed</strong> — never reached 99% accuracy even at ${maxTriedPct}% training data.`)
            );
            g.addEventListener("mouseleave", hideTip);
            g.addEventListener("click", () => { selected = t; renderStrip(); renderSelectedBar(); renderFrontier(); });
            frontierSvg.appendChild(g);
          } else {
            pts.push([cx, yFor(info.majority * 100), info.majority * 100, t]);
          }
        });

        // Connect consecutive valid points
        let d = "";
        for (const p of pts) {
          if (!p) { d += " "; continue; }
          d += (d === "" || d.endsWith(" ") ? "M" : "L") + `${p[0].toFixed(1)},${p[1].toFixed(1)} `;
        }
        if (d.trim()) {
          frontierSvg.appendChild(el("path", {
            d: d.trim(), fill: "none", stroke: ARM_STYLE[a].color,
            "stroke-width": a === "gsquare" ? 2.6 : 1.7,
            "stroke-dasharray": a === "scrambled" ? "4 3" : "",
            opacity: a === "gsquare" ? 1 : 0.78,
          }));
        }

        for (const p of pts) {
          if (!p) continue;
          const dot = el("circle", {
            cx: p[0], cy: p[1], r: a === "gsquare" ? 4.8 : 3.8,
            fill: ARM_STYLE[a].color, stroke: "#ffffff", "stroke-width": 1.3,
          });
          dot.style.cursor = "pointer";
          dot.addEventListener("mousemove", (e) =>
            showTip(e, `${ARM_STYLE[a].label} · ${(FRIENDLY_WORLD[p[3]] || { title: p[3] }).title}`, `Reached 99% test accuracy at <strong>${p[2].toFixed(1)}%</strong> training data.`)
          );
          dot.addEventListener("mouseleave", hideTip);
          dot.addEventListener("click", () => { selected = p[3]; renderStrip(); renderSelectedBar(); renderFrontier(); });
          frontierSvg.appendChild(dot);
        }
      });
    }

    renderStrip();
    renderSelectedBar();
    renderFrontier();
  }

  // --------------------------------------------------------------------------
  // CHAPTER 4: EUCLIDEAN ROTATION VS. MINKOWSKI SPACETIME BOOST + PHASE 3A CHART
  // --------------------------------------------------------------------------
  function initSpacetimeSection() {
    const canvas = document.getElementById("spacetime-canvas");
    const slider = document.getElementById("st-slider");
    const valEl = document.getElementById("st-val");
    const svg = document.getElementById("st-results-svg");
    const stTitleEl = document.getElementById("st-res-title");
    const stCalloutEl = document.getElementById("st-res-callout");
    const tabBtns = Array.from(document.querySelectorAll("[data-st-task]"));

    function drawSpacetime() {
      if (!canvas || !slider) return;
      const s = parseFloat(slider.value) || 0;
      if (valEl) valEl.textContent = (s >= 0 ? "+" : "") + s.toFixed(2);

      const { ctx, w, h } = setupCanvas(canvas);
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, w, h);

      const half = w / 2;
      const cy = h * 0.54;
      const rad = Math.min(half * 0.36, h * 0.36);

      // Divider
      ctx.strokeStyle = "rgba(148,163,184,0.22)";
      ctx.beginPath(); ctx.moveTo(half, 14); ctx.lineTo(half, h - 14); ctx.stroke();

      function drawAxes(cx, title, color) {
        ctx.fillStyle = color;
        ctx.font = "700 11.5px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        ctx.fillText(title, cx, 20);

        ctx.strokeStyle = "rgba(148,163,184,0.28)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(cx - rad * 1.18, cy); ctx.lineTo(cx + rad * 1.18, cy);
        ctx.moveTo(cx, cy - rad * 1.1); ctx.lineTo(cx, cy + rad * 1.1);
        ctx.stroke();
      }

      // ---- LEFT: 2D EUCLIDEAN ROTATION ----
      const lcx = half * 0.5;
      drawAxes(lcx, "Euclidean Rotation (e² = +1)", "#818cf8");

      // Invariant circles
      ctx.strokeStyle = "rgba(129, 140, 248, 0.22)";
      [0.45, 0.85].forEach((r) => {
        ctx.beginPath();
        ctx.arc(lcx, cy, r * rad, 0, Math.PI * 2);
        ctx.stroke();
      });

      const theta = s * (Math.PI / 2);
      const ct = Math.cos(theta), st = Math.sin(theta);
      const rotPt = (x, y) => [lcx + (x * ct - y * st) * rad, cy - (x * st + y * ct) * rad];

      // Warped grid
      ctx.strokeStyle = "rgba(129, 140, 248, 0.55)";
      ctx.lineWidth = 1.25;
      const steps = [-0.6, -0.3, 0, 0.3, 0.6];
      for (const u of steps) {
        ctx.beginPath();
        const a = rotPt(u, -0.6), b = rotPt(u, 0.6);
        ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();

        ctx.beginPath();
        const c = rotPt(-0.6, u), d = rotPt(0.6, u);
        ctx.moveTo(c[0], c[1]); ctx.lineTo(d[0], d[1]); ctx.stroke();
      }
      // Highlighted basis vector
      const rv = rotPt(0.85, 0);
      ctx.strokeStyle = "#c7d2fe";
      ctx.lineWidth = 2.6;
      ctx.beginPath(); ctx.moveTo(lcx, cy); ctx.lineTo(rv[0], rv[1]); ctx.stroke();
      ctx.fillStyle = "#818cf8";
      ctx.beginPath(); ctx.arc(rv[0], rv[1], 5, 0, Math.PI * 2); ctx.fill();

      // ---- RIGHT: MINKOWSKI SPACETIME BOOST ----
      const rcx = half * 1.5;
      drawAxes(rcx, "Spacetime Boost (e₀² = −1)", "#2dd4bf");

      // Light cone (t = ±x)
      ctx.strokeStyle = "rgba(251, 191, 36, 0.55)";
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(rcx - rad * 1.05, cy + rad * 1.05); ctx.lineTo(rcx + rad * 1.05, cy - rad * 1.05);
      ctx.moveTo(rcx - rad * 1.05, cy - rad * 1.05); ctx.lineTo(rcx + rad * 1.05, cy + rad * 1.05);
      ctx.stroke();
      ctx.setLineDash([]);

      // Invariant hyperbolas (t² - x² = ±0.35²)
      ctx.strokeStyle = "rgba(45, 212, 191, 0.25)";
      ctx.lineWidth = 1.1;
      for (const sign of [-1, 1]) {
        ctx.beginPath();
        for (let k = -1.1; k <= 1.1; k += 0.08) {
          const x = Math.sinh(k) * 0.45;
          const y = sign * Math.cosh(k) * 0.45;
          const px = rcx + x * rad, py = cy - y * rad;
          if (k === -1.1) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }

      const phi = s * 0.85;
      const ch = Math.cosh(phi), sh = Math.sinh(phi);
      const boostPt = (x, t) => [rcx + (x * ch + t * sh) * rad, cy - (x * sh + t * ch) * rad];

      ctx.save();
      ctx.beginPath();
      ctx.rect(half + 6, 26, half - 12, h - 32);
      ctx.clip();

      ctx.strokeStyle = "rgba(45, 212, 191, 0.60)";
      ctx.lineWidth = 1.25;
      for (const u of steps) {
        ctx.beginPath();
        const a = boostPt(u, -0.55), b = boostPt(u, 0.55);
        ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();

        ctx.beginPath();
        const c = boostPt(-0.55, u), d = boostPt(0.55, u);
        ctx.moveTo(c[0], c[1]); ctx.lineTo(d[0], d[1]); ctx.stroke();
      }
      // Highlighted timelike vector gliding along hyperbola
      const bv = boostPt(0, 0.45);
      ctx.strokeStyle = "#99f6e4";
      ctx.lineWidth = 2.6;
      ctx.beginPath(); ctx.moveTo(rcx, cy); ctx.lineTo(bv[0], bv[1]); ctx.stroke();
      ctx.fillStyle = "#2dd4bf";
      ctx.beginPath(); ctx.arc(bv[0], bv[1], 5, 0, Math.PI * 2); ctx.fill();
      ctx.restore();

      ctx.fillStyle = "#fbbf24";
      ctx.font = "600 9.5px 'JetBrains Mono', monospace";
      ctx.textAlign = "right";
      ctx.fillText("light cone", w - 12, 38);
    }

    if (slider) slider.addEventListener("input", drawSpacetime);
    window.addEventListener("resize", drawSpacetime);
    drawSpacetime();

    // ---- Phase 3A Bar Chart ----
    let activeTask = "s5_seq";

    const FRIENDLY_P3 = {
      "geoglu[Cl(3,1) M4(R)]": { label: "Spacetime Cl(3,1)", color: "#0d9488", tag: "Spacetime" },
      "geoglu[Cl(1,3) M2(H)]": { label: "Spacetime Cl(1,3)", color: "#0f766e", tag: "Spacetime" },
      "geoglu[Cl(2,2) M4(R)]": { label: "Split Space Cl(2,2)", color: "#14b8a6", tag: "Split" },
      "geoglu[Cl(3,0) M2(C)]": { label: "3D Space Cl(3,0)", color: "#6366f1", tag: "Euclidean" },
      "geoglu[Cl(4,0) M2(H)]": { label: "4D Space Cl(4,0)", color: "#818cf8", tag: "Euclidean" },
      "dense-swiglu": { label: "Standard SwiGLU", color: "#64748b", tag: "Baseline" },
      "scrambled[D=16]": { label: "Scrambled (16D)", color: "#d97706", tag: "Control" },
    };

    function renderP3Chart() {
      if (!svg) return;
      svg.innerHTML = "";
      if (stTitleEl) {
        stTitleEl.textContent =
          activeTask === "s5_seq"
            ? "Result: 5-Card Permutation Sequences (S₅)"
            : "Result: 3D Cube Rotation & Flip Chains (Oₕ)";
      }
      const rows = (DATA.phases && DATA.phases.phase3_seq) || [];
      const picked = rows
        .filter((r) => FRIENDLY_P3[r.arm] && r[activeTask])
        .sort((a, b) => b[activeTask].mean - a[activeTask].mean);

      const valOf = (armName) => {
        const hit = rows.find((r) => r.arm === armName && r[activeTask]);
        return hit ? `${(hit[activeTask].mean * 100).toFixed(1)}%` : "—";
      };

      if (stCalloutEl) {
        stCalloutEl.innerHTML =
          activeTask === "s5_seq"
            ? `<strong>Big surprise:</strong> All three spacetime-like signatures (<code>Cl(3,1)</code> <strong>${valOf("geoglu[Cl(3,1) M4(R)]")}</strong>, <code>Cl(1,3)</code> <code>${valOf("geoglu[Cl(1,3) M2(H)]")}</code>, <code>Cl(2,2)</code> <code>${valOf("geoglu[Cl(2,2) M4(R)]")}</code>) crushed 4D Euclidean space (<code>${valOf("geoglu[Cl(4,0) M2(H)]")}</code>), standard <code>SwiGLU</code> (<code>${valOf("dense-swiglu")}</code>), and 16D Scrambled (<code>${valOf("scrambled[D=16]")}</code>)!`
            : `<strong>Honest contrast on 3D Cube Chains (FFN-only):</strong> Indefinite <code>Cl(2,2)</code> (<code>${valOf("geoglu[Cl(2,2) M4(R)]")}</code>) and <code>Cl(1,3)</code> (<code>${valOf("geoglu[Cl(1,3) M2(H)]")}</code>) still beat 4D Euclidean (<code>${valOf("geoglu[Cl(4,0) M2(H)]")}</code>) and standard <code>SwiGLU</code> (<code>${valOf("dense-swiglu")}</code>), while 16D Scrambled (<code>${valOf("scrambled[D=16]")}</code>) slightly leads inside FFNs—until Chapter 5 puts Clifford geometry inside <em>Attention</em>, jumping straight to <strong>99.9%–100.0%</strong>!`;
      }

      const W = 520, H = 235;
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      const padL = 152, padR = 76, padT = 14, padB = 26;
      const plotW = W - padL - padR;
      const rowH = (H - padT - padB) / Math.max(1, picked.length);

      [0, 25, 50, 75, 100].forEach((p) => {
        const x = padL + (p / 100) * plotW;
        svg.appendChild(el("line", { x1: x, y1: padT, x2: x, y2: H - padB, stroke: "#e4e4e7", "stroke-dasharray": p ? "3 3" : "" }));
        svg.appendChild(el("text", { x, y: H - 9, "text-anchor": "middle", fill: "#71717a", "font-size": 9.5, "font-family": "JetBrains Mono, monospace" }, `${p}%`));
      });

      picked.forEach((r, i) => {
        const meta = FRIENDLY_P3[r.arm];
        const val = r[activeTask];
        const pct = val.mean * 100;
        const cy = padT + i * rowH + rowH / 2;
        const bh = Math.min(20, rowH * 0.62);

        svg.appendChild(el("text", {
          x: padL - 10, y: cy + 4, "text-anchor": "end", fill: "#18181b",
          "font-size": 11.5, "font-weight": meta.tag === "Spacetime" ? "700" : "500",
        }, meta.label));

        const bw = Math.max(3, (pct / 100) * plotW);
        const rect = el("rect", {
          x: padL, y: cy - bh / 2, width: bw, height: bh, rx: 5,
          fill: meta.color, opacity: meta.tag === "Spacetime" ? 0.95 : 0.80,
        });
        rect.style.cursor = "pointer";
        rect.addEventListener("mousemove", (e) =>
          showTip(e, `${meta.label} (${r.arm})`, `Accuracy: <strong>${fmtMeanStd(val, 1, true)}</strong><br>Params: ${r.params.toLocaleString()} · Time: ${r.timeSec ? r.timeSec.toFixed(1) + "s" : "—"}`)
        );
        rect.addEventListener("mouseleave", hideTip);
        svg.appendChild(rect);

        svg.appendChild(el("text", {
          x: padL + bw + 7, y: cy + 4, fill: meta.color,
          "font-size": 11, "font-weight": "700", "font-family": "JetBrains Mono, monospace",
        }, `${pct.toFixed(1)}%`));
      });
    }

    tabBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        tabBtns.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        activeTask = btn.dataset.stTask;
        renderP3Chart();
      });
    });

    renderP3Chart();
  }

  // --------------------------------------------------------------------------
  // CHAPTER 5: ATTENTION COPY-VS-COMPOSE TOY + REAL LEARNED HEAD GATE HEATMAP
  // --------------------------------------------------------------------------
  function initAttentionSection() {
    const sentEl = document.getElementById("attn-sentence");
    const outEl = document.getElementById("attn-demo-out");
    const slider = document.getElementById("gate-slider");
    const valEl = document.getElementById("gate-val");
    const demoBtns = Array.from(document.querySelectorAll("[data-attn-demo]"));
    const gatesSvg = document.getElementById("int-gates-svg");

    let mode = "copy";

    function renderToy() {
      if (!sentEl || !outEl || !slider) return;
      const g = parseFloat(slider.value);
      if (valEl) valEl.textContent = `g = ${g.toFixed(2)}`;

      // Exact Phase 4C variance-preserving convex weights: ((1-g)C + gP) / sqrt((1-g)^2 + g^2)
      const norm = Math.sqrt((1 - g) * (1 - g) + g * g);
      const copyShare = Math.round(((1 - g) / norm) * 100);
      const compShare = Math.round((g / norm) * 100);

      if (mode === "copy") {
        sentEl.innerHTML =
          `<span class="tok key">Lily</span>` +
          `<span class="tok">lost</span><span class="tok">her</span><span class="tok">red</span><span class="tok">ball.</span>` +
          `<span class="tok">Later,</span><span class="tok">she</span><span class="tok">told</span><span class="tok">Mom</span>` +
          `<span class="tok query">[who?]</span>`;

        let status, color, pred;
        if (g <= 0.44) {
          pred = `"Lily" (clean copy!)`;
          color = "var(--emerald)";
          status = `<strong>Sweet spot for Copy heads!</strong> Keeping <code>g</code> below 0.45 passes the retrieved name <code>Context</code> straight through untouched—just like our trained TinyStories Copy heads learned automatically.`;
        } else if (g <= 0.72) {
          pred = `"Lily" (slightly mixed with query)`;
          color = "var(--amber)";
          status = `<strong>Balanced middle ground (init g = 0.50).</strong> Still retrieves the name, while letting gradients smoothly slide the head left (Copy) or right (Compose) during training.`;
        } else {
          pred = `"Lily ∘ [who?]" (noisy distortion!)`;
          color = "var(--rose)";
          status = `<strong>The Phase 4B Copy-Head Conflict!</strong> Locking <code>g = 1.0</code> forces every head to geometrically multiply the retrieved name by the query—hurting plain recall on English stories.`;
        }

        outEl.innerHTML = `
          <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.45rem;">
            <span style="font-weight:700;color:${color};">Output: ${pred}</span>
            <span style="font-family:var(--font-mono);font-size:0.76rem;color:var(--muted);">Copy ${copyShare}% · Compose ${compShare}%</span>
          </div>
          <div style="font-size:0.84rem;color:var(--ink-2);">${status}</div>`;
      } else {
        sentEl.innerHTML =
          `<span class="tok">The</span><span class="tok">box</span><span class="tok">was</span>` +
          `<span class="tok query">NOT</span>` +
          `<span class="tok key">heavy</span>` +
          `<span class="tok">, so</span><span class="tok">it</span><span class="tok">felt</span>` +
          `<span class="tok query">[?]</span>`;

        let status, color, pred;
        if (g >= 0.56) {
          pred = `"light" (NOT ∘ heavy → flipped!)`;
          color = "var(--teal)";
          status = `<strong>Sweet spot for Compose heads!</strong> Applying the query operator (<code>NOT</code> / rotation / permutation) directly onto the retrieved value transforms the state in one step—why 5-card shuffles hit <strong>99.9%</strong>!`;
        } else if (g >= 0.30) {
          pred = `"half-flipped blend"`;
          color = "var(--amber)";
          status = `<strong>Balanced blend (g ≈ 0.50).</strong> Mixes both the original attribute and the transformed state—great starting point before heads specialize.`;
        } else {
          pred = `"heavy" (ignored NOT!)`;
          color = "var(--rose)";
          status = `<strong>Pure Copy fails relational composition!</strong> Copying <code>heavy</code> verbatim ignores the relational transform—standard attention has to defer the composition to later FFN layers.`;
        }

        outEl.innerHTML = `
          <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.45rem;">
            <span style="font-weight:700;color:${color};">Output: ${pred}</span>
            <span style="font-family:var(--font-mono);font-size:0.76rem;color:var(--muted);">Copy ${copyShare}% · Compose ${compShare}%</span>
          </div>
          <div style="font-size:0.84rem;color:var(--ink-2);">${status}</div>`;
      }
    }

    demoBtns.forEach((b) => {
      b.addEventListener("click", () => {
        demoBtns.forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        mode = b.dataset.attnDemo;
        // Nudge slider to the illustrating extreme if user hasn't dragged
        if (slider) slider.value = mode === "copy" ? "0.40" : "0.65";
        renderToy();
      });
    });

    if (slider) slider.addEventListener("input", renderToy);
    renderToy();

    // ---- Real Learned Head Gates Heatmap (#int-gates-svg) ----
    if (!gatesSvg) return;
    gatesSvg.innerHTML = "";
    const gatesRoot = (DATA.phases && DATA.phases.phase4c_gates) || {};
    const tsLayers = (gatesRoot.tinystories && gatesRoot.tinystories["geo-gate+dense-swiglu[Cl(3,1)]"]) || [];
    const seqLayers = (gatesRoot.seq && gatesRoot.seq["geo-gate[Cl(3,1)] + swiglu@s5_seq"]) || [];

    const W = 520, H = 232;
    gatesSvg.setAttribute("viewBox", `0 0 ${W} ${H}`);

    function gateColor(g) {
      // Diverging: <0.50 -> indigo/purple (Copy), 0.50 -> warm gray, >0.50 -> teal (Compose)
      const clamped = Math.max(0.36, Math.min(0.66, g));
      if (clamped < 0.50) {
        const t = (0.50 - clamped) / 0.14; // 0..1
        const r = Math.round(236 - t * (236 - 79));
        const gr = Math.round(238 - t * (238 - 70));
        const b = Math.round(244 - t * (244 - 229));
        return `rgb(${r},${gr},${b})`;
      } else {
        const t = (clamped - 0.50) / 0.16;
        const r = Math.round(236 - t * (236 - 13));
        const gr = Math.round(238 - t * (238 - 148));
        const b = Math.round(244 - t * (244 - 136));
        return `rgb(${r},${gr},${b})`;
      }
    }

    // Left panel: TinyStories (6 layers x 12 heads)
    gatesSvg.appendChild(el("text", { x: 28, y: 18, fill: "#18181b", "font-size": 11.5, "font-weight": "700" },
      "English Stories (6 Layers × 12 Heads)"));
    gatesSvg.appendChild(el("text", { x: 28, y: 31, fill: "#71717a", "font-size": 9.5 },
      "Deep layers auto-specialize Copy heads (purple)"));

    const lOx = 32, lOy = 42, cellW = 21.5, cellH = 21.5, gap = 2.5;
    tsLayers.forEach((lay, li) => {
      const y = lOy + li * (cellH + gap);
      gatesSvg.appendChild(el("text", {
        x: lOx - 6, y: y + cellH / 2 + 3.5, "text-anchor": "end",
        fill: "#71717a", "font-size": 9.5, "font-family": "JetBrains Mono, monospace",
      }, `L${lay.layer}`));

      lay.gates.forEach((g, hi) => {
        const x = lOx + hi * (cellW + gap);
        const r = el("rect", {
          x, y, width: cellW, height: cellH, rx: 4,
          fill: gateColor(g), stroke: g < 0.45 ? "#4f46e5" : "rgba(0,0,0,0.06)",
          "stroke-width": g < 0.45 ? 1.5 : 0.8,
        });
        r.style.cursor = "pointer";
        r.addEventListener("mousemove", (e) => {
          const role = g < 0.46 ? "Copy Head (passes Context through)" : g > 0.51 ? "Compose Head (Clifford Q ∘ C)" : "Balanced Hybrid";
          showTip(e, `TinyStories · Layer ${lay.layer}, Head ${hi}`, `Learned gate: <strong>g = ${g.toFixed(3)}</strong><br>Role: <strong>${role}</strong>`);
        });
        r.addEventListener("mouseleave", hideTip);
        gatesSvg.appendChild(r);
      });
    });

    // Right panel: S5 Shuffles (3 layers x 4 heads)
    const rOx = 352;
    gatesSvg.appendChild(el("text", { x: rOx - 8, y: 18, fill: "#18181b", "font-size": 11.5, "font-weight": "700" },
      "5-Card Shuffles (S₅)"));
    gatesSvg.appendChild(el("text", { x: rOx - 8, y: 31, fill: "#71717a", "font-size": 9.5 },
      "100% of heads choose Compose"));

    const sCell = 32, sGap = 5;
    seqLayers.forEach((lay, li) => {
      const y = lOy + 12 + li * (sCell + sGap);
      gatesSvg.appendChild(el("text", {
        x: rOx - 8, y: y + sCell / 2 + 4, "text-anchor": "end",
        fill: "#71717a", "font-size": 10, "font-family": "JetBrains Mono, monospace",
      }, `L${lay.layer}`));

      lay.gates.forEach((g, hi) => {
        const x = rOx + hi * (sCell + sGap);
        const r = el("rect", {
          x, y, width: sCell, height: sCell, rx: 5,
          fill: gateColor(g), stroke: "rgba(0,0,0,0.08)",
        });
        r.style.cursor = "pointer";
        r.addEventListener("mousemove", (e) =>
          showTip(e, `5-Card Shuffles (S₅) · Layer ${lay.layer}, Head ${hi}`, `Learned gate: <strong>g = ${g.toFixed(3)}</strong><br>Every single head slides &gt; 0.50 into Compose mode!`)
        );
        r.addEventListener("mouseleave", hideTip);
        gatesSvg.appendChild(r);

        gatesSvg.appendChild(el("text", {
          x: x + sCell / 2, y: y + sCell / 2 + 3.5, "text-anchor": "middle",
          fill: g > 0.56 ? "#ffffff" : "#18181b",
          "font-size": 9, "font-weight": "700", "font-family": "JetBrains Mono, monospace",
          "pointer-events": "none",
        }, g.toFixed(2)));
      });
    });

    // Colorbar legend at bottom
    const barY = H - 24;
    const defs = el("defs");
    const grad = el("linearGradient", { id: "intGateGrad", x1: "0%", y1: "0%", x2: "100%", y2: "0%" });
    grad.appendChild(el("stop", { offset: "0%", "stop-color": "#4f46e5" }));
    grad.appendChild(el("stop", { offset: "48%", "stop-color": "#eceef4" }));
    grad.appendChild(el("stop", { offset: "100%", "stop-color": "#0d9488" }));
    defs.appendChild(grad);
    gatesSvg.appendChild(defs);

    gatesSvg.appendChild(el("rect", { x: 110, y: barY, width: 300, height: 8, rx: 4, fill: "url(#intGateGrad)", stroke: "#d4d4d8", "stroke-width": 0.6 }));
    gatesSvg.appendChild(el("text", { x: 102, y: barY + 7, "text-anchor": "end", fill: "#4f46e5", "font-size": 9.5, "font-weight": "700" }, "0.36 Copy"));
    gatesSvg.appendChild(el("text", { x: 260, y: barY - 4, "text-anchor": "middle", fill: "#71717a", "font-size": 9 }, "0.50 (start)"));
    gatesSvg.appendChild(el("text", { x: 418, y: barY + 7, "text-anchor": "start", fill: "#0d9488", "font-size": 9.5, "font-weight": "700" }, "0.66 Compose"));
  }

  // --------------------------------------------------------------------------
  // CHAPTER 6: 50M → 124M REAL-WORLD GPT SCALE-UP (WEB, CODE & MATH)
  // --------------------------------------------------------------------------
  function initScaleUpChapter() {
    const svg = document.getElementById("ch6-scale-svg");
    const titleEl = document.getElementById("ch6-viz-title");
    const subEl = document.getElementById("ch6-viz-sub");
    const calloutEl = document.getElementById("ch6-viz-callout");
    const tabBtns = Array.from(document.querySelectorAll("#ch6-viz-tabs [data-ch6-viz]"));
    const p5 = DATA.phases && DATA.phases.phase5;
    const p6 = DATA.phases && DATA.phases.phase6;
    if (!svg || (!p5 && !p6)) return;

    const LABELS = {
      "diag-tok-swiglu": { label: "1D Token-Gate (diag-tok)", color: "#4f46e5", hi: true },
      "diag-swiglu": { label: "1D Static Gate (diag)", color: "#6366f1", hi: false },
      "headsplit-tok-swiglu": { label: "Disjoint Head-Split (4+4)", color: "#059669", hi: true },
      "sta-tok-swiglu": { label: "Spacetime Token-Gate (sta-tok)", color: "#0d9488", hi: true },
      "sta-swiglu": { label: "Spacetime Static (sta)", color: "#14b8a6", hi: false },
      "std-swiglu": { label: "Standard GPT (std)", color: "#64748b", hi: false },
      "hybrid-swiglu": { label: "Shared-Q Hybrid (static)", color: "#d97706", hi: false },
      "hybrid-tok-swiglu": { label: "Shared-Q Hybrid (token)", color: "#b45309", hi: false },
    };

    let vizMode = "124m";

    function renderViz() {
      svg.innerHTML = "";
      const W = 520, H = 256;
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

      const sta124 = ((p6 && p6.codemath124m) || []).find((a) => a.arm === "sta-tok-swiglu");
      const diag124 = ((p6 && p6.codemath124m) || []).find((a) => a.arm === "diag-tok-swiglu");

      if (vizMode === "124m" && sta124 && sta124.g0ByLayerMath && sta124.g0ByLayerMath.length === 12) {
        if (titleEl) titleEl.textContent = "Discovery B: 124M 3-Stage Circuit (L0 → L11)";
        if (subEl) subEl.textContent = "Math prompt: G0 % (teal bars), gate g(xₜ) (indigo line), dashed = 1D diag G0 (~6%)";
        if (calloutEl) {
          calloutEl.innerHTML =
            `<strong>Scaling convergence:</strong> Growing from 50M → 124M shrank the raw-loss gap between Spacetime ` +
            `(<code>sta-tok</code>, <strong>2.0764</strong>) and 1D Token-Gating (<code>diag-tok</code>, <strong>2.0725</strong>) ` +
            `by <strong>2.7× overall</strong> and <strong>6.4× on Python Code</strong>—while both easily beat Standard GPT (<code>2.0863</code>)!`;
        }

        const pl = 42, pr = 42, pt = 30, pb = 30;
        const plotW = W - pl - pr, plotH = H - pt - pb;
        const stepX = plotW / 12;
        const xOf = (i) => pl + (i + 0.5) * stepX;
        const syG0 = (v) => pt + (1 - v / 0.90) * plotH;
        const syGate = (g) => pt + (1 - (g - 0.35) / 0.35) * plotH;

        [
          { l0: 0, l1: 5, fill: "rgba(13,148,136,0.08)", lbl: "S1: Identity", col: "#0f766e" },
          { l0: 5, l1: 8, fill: "rgba(79,70,229,0.08)", lbl: "S2: Copy", col: "#4338ca" },
          { l0: 8, l1: 12, fill: "rgba(217,119,6,0.08)", lbl: "S3: Compose", col: "#b45309" },
        ].forEach((b) => {
          const bx = pl + b.l0 * stepX, bw = (b.l1 - b.l0) * stepX;
          svg.appendChild(el("rect", { x: bx, y: pt, width: bw, height: plotH, rx: 4, fill: b.fill }));
          svg.appendChild(el("text", { x: bx + bw / 2, y: pt - 9, "text-anchor": "middle", fill: b.col, "font-size": 9.5, "font-weight": "700" }, b.lbl));
        });

        [0, 0.2, 0.4, 0.6, 0.8].forEach((yv) => {
          const y = syG0(yv);
          svg.appendChild(el("line", { x1: pl, y1: y, x2: W - pr, y2: y, stroke: "#e4e4e7" }));
          svg.appendChild(el("text", { x: pl - 6, y: y + 3.5, "text-anchor": "end", fill: "#0f766e", "font-size": 9, "font-family": "JetBrains Mono, monospace" }, `${Math.round(yv * 100)}%`));
        });
        [0.40, 0.50, 0.60, 0.70].forEach((g) => {
          const y = syGate(g);
          svg.appendChild(el("text", { x: W - pr + 6, y: y + 3.5, fill: "#4f46e5", "font-size": 9, "font-family": "JetBrains Mono, monospace" }, g.toFixed(2)));
        });

        const gArr = sta124.gateByLayerMath || [];
        sta124.g0ByLayerMath.forEach((v, i) => {
          const cx = xOf(i), bw = 18;
          const y = syG0(v), bh = pt + plotH - y;
          const r = el("rect", { x: cx - bw / 2, y, width: bw, height: bh, rx: 3.5, fill: "#0d9488", opacity: 0.34 });
          r.style.cursor = "pointer";
          r.addEventListener("mousemove", (e) =>
            showTip(e, `Layer ${i} (124M Spacetime)`, `Scalar Identity G0: <strong>${(v * 100).toFixed(1)}%</strong><br>Mean Gate g(xₜ): <strong>${gArr[i].toFixed(3)}</strong>`)
          );
          r.addEventListener("mouseleave", hideTip);
          svg.appendChild(r);
          if (i === 0 || i === 4 || i === 11) {
            const lblY = i === 4 ? y + 14 : y - 5;
            svg.appendChild(el("text", { x: cx, y: lblY, "text-anchor": "middle", fill: "#0f766e", "font-size": 9, "font-weight": "700", "font-family": "JetBrains Mono, monospace" }, `${Math.round(v * 100)}%`));
          }
          svg.appendChild(el("text", { x: cx, y: H - 10, "text-anchor": "middle", fill: "#52525b", "font-size": 9.2, "font-family": "JetBrains Mono, monospace" }, `L${i}`));
        });

        if (diag124 && diag124.g0ByLayerMath && diag124.g0ByLayerMath.length === 12) {
          const dPts = diag124.g0ByLayerMath.map((v, i) => `${xOf(i).toFixed(1)},${syG0(v).toFixed(1)}`).join(" ");
          svg.appendChild(el("polyline", { points: dPts, fill: "none", stroke: "#71717a", "stroke-width": 1.6, "stroke-dasharray": "4 3" }));
        }

        const gPts = gArr.map((g, i) => `${xOf(i).toFixed(1)},${syGate(g).toFixed(1)}`).join(" ");
        svg.appendChild(el("polyline", { points: gPts, fill: "none", stroke: "#4f46e5", "stroke-width": 2.6, "stroke-linejoin": "round" }));
        gArr.forEach((g, i) => {
          const cx = xOf(i), cy = syGate(g);
          const c = el("circle", { cx, cy, r: 3.6, fill: "#4f46e5", stroke: "#ffffff", "stroke-width": 1.2 });
          c.style.cursor = "pointer";
          c.addEventListener("mousemove", (e) =>
            showTip(e, `Layer ${i} Token Gate`, `Mean g(xₜ): <strong>${g.toFixed(3)}</strong><br>${i < 5 ? "Stage 1: Identity Anchor" : i < 8 ? "Stage 2: Copy Bottleneck" : "Stage 3: 4D Clifford Compose"}`)
          );
          c.addEventListener("mouseleave", hideTip);
          svg.appendChild(c);
          if (i === 5 || i === 11) {
            svg.appendChild(el("text", { x: cx, y: cy - 9, "text-anchor": "middle", fill: "#4338ca", "font-size": 9, "font-weight": "700", "font-family": "JetBrains Mono, monospace" }, `g=${g.toFixed(2)}`));
          }
        });
        return;
      }

      // 50M 8-Arm Gatekeeper bar chart
      const rows = ((p5 && p5.codemath50m) || []).slice().sort((a, b) => a.valMix - b.valMix);
      if (titleEl) titleEl.textContent = `Discovery B: 50M Code + Math (${rows.length} Arms + Head-Split Gatekeeper)`;
      if (subEl) subEl.textContent = "Lower validation loss is better · splitting heads cures Shared-Q interference (#8 → #3)";
      if (calloutEl) {
        calloutEl.innerHTML =
          `<strong>Disjoint Head-Split Proof:</strong> Mixing 1D &amp; Spacetime on the <em>same</em> Query (<code>hybrid</code>, <code>2.5136</code>, #8) ` +
          `crushed <code>G0</code> in half. Putting 4 1D + 4 Spacetime heads on <strong>separate heads</strong> (<code>headsplit-tok</code>, <strong>2.4953</strong>) ` +
          `cured interference completely and jumped from <strong>#8 → #3</strong>!`;
      }

      const padL = 192, padR = 72, padT = 12, padB = 28;
      const plotW = W - padL - padR;
      const rowH = (H - padT - padB) / Math.max(1, rows.length);
      const lo = 2.48, hi = 2.52;

      [2.48, 2.49, 2.50, 2.51, 2.52].forEach((v, idx) => {
        const x = padL + ((v - lo) / (hi - lo)) * plotW;
        svg.appendChild(el("line", { x1: x, y1: padT, x2: x, y2: H - padB, stroke: "#e4e4e7", "stroke-dasharray": idx ? "3 3" : "" }));
        svg.appendChild(el("text", { x, y: H - 10, "text-anchor": "middle", fill: "#71717a", "font-size": 9.2, "font-family": "JetBrains Mono, monospace" }, v.toFixed(2)));
      });

      rows.forEach((r, i) => {
        const m = LABELS[r.arm] || { label: r.arm, color: "#64748b", hi: false };
        const cy = padT + i * rowH + rowH / 2;
        const bh = Math.min(18, rowH * 0.64);
        const frac = Math.max(0.08, (r.valMix - lo) / (hi - lo));
        const bw = frac * plotW;
        svg.appendChild(el("text", {
          x: padL - 10, y: cy + 3.5, "text-anchor": "end", fill: "#18181b",
          "font-size": 10.4, "font-weight": m.hi ? "700" : "500",
        }, m.label));
        const rect = el("rect", {
          x: padL, y: cy - bh / 2, width: bw, height: bh, rx: 4.5,
          fill: m.color, opacity: m.hi ? 0.94 : 0.76,
        });
        rect.style.cursor = "pointer";
        rect.addEventListener("mousemove", (e) =>
          showTip(e, m.label, `Mix Loss: <strong>${r.valMix.toFixed(4)}</strong><br>Code: ${r.valCode.toFixed(4)} · Math: ${r.valMath.toFixed(4)} · Prose: ${r.valProse.toFixed(4)}<br>Induction Copy: <strong>${(r.inductionAcc * 100).toFixed(1)}%</strong>`)
        );
        rect.addEventListener("mouseleave", hideTip);
        svg.appendChild(rect);
        svg.appendChild(el("text", {
          x: padL + bw + 6, y: cy + 3.5, fill: m.color,
          "font-size": 10.2, "font-weight": "700", "font-family": "JetBrains Mono, monospace",
        }, r.valMix.toFixed(4)));
      });
    }

    tabBtns.forEach((b) => {
      b.addEventListener("click", () => {
        tabBtns.forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        vizMode = b.dataset.ch6Viz;
        renderViz();
      });
    });

    renderViz();
  }

  // --------------------------------------------------------------------------
  // CHAPTER 7: HONEST SCORECARD BENCHMARK EXPLORER
  // --------------------------------------------------------------------------
  function initScorecard() {
    const titleEl = document.getElementById("score-title");
    const subEl = document.getElementById("score-sub");
    const svg = document.getElementById("score-svg");
    const notesEl = document.getElementById("score-notes");
    const btns = Array.from(document.querySelectorAll("[data-score-view]"));
    if (!svg || !notesEl) return;

    const TS_META = {
      "geo-gate+dense-swiglu[Cl(3,1)]": { label: "Spacetime Attn Cl(3,1)", color: "#0d9488", highlight: true },
      "geo-gate+dense-geoglu[Cl(3,1)]": { label: "Full Spacetime (Zero Act.)", color: "#0f766e", highlight: true },
      "geo-gate+dense-swiglu[Cl(3,0)]": { label: "3D Space Attn Cl(3,0)", color: "#14b8a6", highlight: false },
      "diag-res-gate+dense-swiglu[Cl(3,0)]": { label: "Elementwise Gated Attn", color: "#6366f1", highlight: false },
      "std+dense-swiglu[Cl(3,0)]": { label: "Standard Transformer", color: "#64748b", highlight: false },
      "scrambled-gate+dense-swiglu[Cl(3,0)]": { label: "Scrambled Control (8D)", color: "#d97706", highlight: false },
      "scrambled-gate+dense-swiglu[Cl(4,0)]": { label: "Scrambled Control (16D)", color: "#b45309", highlight: false },
    };

    const SEQ_META = {
      "geo-gate[Cl(3,1)] + swiglu": { label: "Spacetime Attn Cl(3,1)", color: "#0d9488", highlight: true },
      "geo-gate[Cl(3,1)] + geoglu[Cl(3,1)]": { label: "Full Spacetime (Zero Act.)", color: "#0f766e", highlight: true },
      "geo-gate[Cl(3,0)] + swiglu": { label: "3D Space Attn Cl(3,0)", color: "#14b8a6", highlight: false },
      "sandwich-gate[Cl(3,0)] + swiglu": { label: "3D Sandwich Attn", color: "#0ea5e9", highlight: false },
      "diag-res-gate + swiglu": { label: "Elementwise Gated Attn", color: "#6366f1", highlight: false },
      "std + swiglu": { label: "Standard Transformer", color: "#64748b", highlight: false },
      "scrambled-gate[Cl(3,0)] + swiglu": { label: "Scrambled Control (8D)", color: "#d97706", highlight: false },
      "scrambled-gate[Cl(4,0)] + swiglu": { label: "Scrambled Control (16D)", color: "#b45309", highlight: false },
    };

    let view = "scale124m";

    function render() {
      svg.innerHTML = "";
      const W = 520, H = 265;
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

      if (view === "scale124m") {
        const p6 = (DATA.phases && DATA.phases.phase6) || {};
        const rows = (p6.codemath124m || []).slice().sort((a, b) => a.valMix - b.valMix);
        const P6_META = {
          "diag-tok-swiglu": { label: "1D Token-Gate (diag-tok)", color: "#4f46e5", highlight: true },
          "sta-tok-swiglu": { label: "Spacetime Token-Gate (sta-tok)", color: "#0d9488", highlight: true },
          "std-swiglu": { label: "Standard GPT-2 Small (std)", color: "#64748b", highlight: false },
        };

        titleEl.textContent = "124M GPT-2 Small on Code + Math + Web Prose (2.5B Tokens · 3 Arms)";
        subEl.textContent = "Validation Cross-Entropy Loss — LOWER is better (exact 124M iso-parameter runs, 12 layers, 144 heads)";

        const lo = 2.065, hi = 2.092;
        const padL = 192, padR = 76, padT = 20, padB = 36;
        const plotW = W - padL - padR;
        const rowH = (H - padT - padB) / Math.max(1, rows.length);

        [2.065, 2.072, 2.079, 2.086, 2.092].forEach((val, t) => {
          const x = padL + ((val - lo) / (hi - lo)) * plotW;
          svg.appendChild(el("line", { x1: x, y1: padT, x2: x, y2: H - padB, stroke: "#e4e4e7", "stroke-dasharray": t ? "3 3" : "" }));
          svg.appendChild(el("text", { x, y: H - 16, "text-anchor": "middle", fill: "#71717a", "font-size": 9.5, "font-family": "JetBrains Mono, monospace" }, val.toFixed(3)));
        });
        svg.appendChild(el("text", { x: padL + plotW / 2, y: H - 2, "text-anchor": "middle", fill: "#a1a1aa", "font-size": 9 },
          "Zoomed scale (2.065–2.092 Loss) · Lower = Better"));

        rows.forEach((r, i) => {
          const m = P6_META[r.arm] || { label: r.arm, color: "#64748b", highlight: false };
          const cy = padT + i * rowH + rowH / 2 - 4;
          const bh = 28;
          const bw = Math.max(10, ((r.valMix - lo) / (hi - lo)) * plotW);
          svg.appendChild(el("text", {
            x: padL - 10, y: cy + 4, "text-anchor": "end", fill: "#18181b",
            "font-size": 11, "font-weight": m.highlight ? "700" : "500",
          }, m.label));
          const rect = el("rect", {
            x: padL, y: cy - bh / 2, width: bw, height: bh, rx: 6,
            fill: m.color, opacity: m.highlight ? 0.94 : 0.78,
          });
          rect.style.cursor = "pointer";
          rect.addEventListener("mousemove", (e) =>
            showTip(e, m.label, `Mix Loss: <strong>${r.valMix.toFixed(4)}</strong> (${r.valPpl.toFixed(2)} PPL)<br>Code: ${r.valCode.toFixed(4)} · Math: ${r.valMath.toFixed(4)} · Prose: ${r.valProse.toFixed(4)}<br>Ind Copy: <strong>${(r.inductionAcc * 100).toFixed(1)}%</strong> · Math Alg: <strong>${(r.mathAlgAcc * 100).toFixed(0)}%</strong> · HellaSwag: ${(r.hellaswagAcc * 100).toFixed(1)}%`)
          );
          rect.addEventListener("mouseleave", hideTip);
          svg.appendChild(rect);
          svg.appendChild(el("text", {
            x: padL + bw + 7, y: cy + 4, fill: m.color,
            "font-size": 11, "font-weight": "700", "font-family": "JetBrains Mono, monospace",
          }, r.valMix.toFixed(4)));
          svg.appendChild(el("text", {
            x: padL, y: cy + bh / 2 + 13, fill: "#71717a",
            "font-size": 9.2, "font-family": "JetBrains Mono, monospace",
          }, `Code ${r.valCode.toFixed(4)} · Ind ${(r.inductionAcc * 100).toFixed(1)}% · Math Alg ${(r.mathAlgAcc * 100).toFixed(0)}%`));
        });

        notesEl.innerHTML = `
          <div class="card-soft" style="margin-bottom:0.7rem;">
            <span class="badge-inline badge-indigo">#1 Raw Loss · Both Gated Arms Beat GPT-2 Small</span>
            <div style="font-size:0.88rem;color:var(--ink-2);">
              <strong>diag-tok</strong> (<code>2.0725</code>, 7.94 PPL) and <strong>sta-tok</strong> (<code>2.0764</code>, 7.98 PPL) both beat Standard GPT (<code>2.0863</code>, 8.05 PPL)—and growing 50M → 124M shrank the <code>sta-tok</code> vs <code>diag-tok</code> gap <strong>2.7× overall</strong> &amp; <strong>6.4× on Code</strong>!
            </div>
          </div>
          <div class="card-soft" style="margin-bottom:0.7rem;">
            <span class="badge-inline badge-teal">#1 Structure, Copying &amp; Order Sensitivity · Spacetime</span>
            <div style="font-size:0.88rem;color:var(--ink-2);">
              <strong>sta-tok</strong> leads Induction Copy (<strong>96.4%</strong>), Math Algebra (<strong>80% / +2.02</strong> vs 73%), Non-Commutative Order margin (<strong>+0.70 nats</strong> ahead of <code>diag-tok</code>), and held-out Python algorithms PPL (<strong>1.85</strong> vs 1.92).
            </div>
          </div>
          <div class="card-soft">
            <span class="badge-inline badge-amber">Causal Proof · Freezing Token Gates Hurts Both</span>
            <div style="font-size:0.88rem;color:var(--ink-2);">
              Replacing dynamic <code>g(xₜ)</code> with static averages causally drops copying by <strong>−9.8%</strong> (<code>sta-tok</code>) and <strong>−8.1%</strong> (<code>diag-tok</code>)—proving per-token switching is genuinely doing the work.
            </div>
          </div>`;
        return;
      }

      if (view === "codemath50m" || view === "fineweb50m") {
        const p5 = (DATA.phases && DATA.phases.phase5) || {};
        const isCM = view === "codemath50m";
        const rawRows = (isCM ? p5.codemath50m : p5.fineweb50m) || [];
        const rows = rawRows.slice().sort((a, b) => (isCM ? a.valMix - b.valMix : a.valLoss - b.valLoss));
        const P5_META = {
          "diag-tok-swiglu": { label: "1D Token-Gate (diag-tok)", color: "#4f46e5", highlight: true },
          "diag-swiglu": { label: "1D Static Gate (diag)", color: "#6366f1", highlight: false },
          "headsplit-tok-swiglu": { label: "Disjoint Head-Split (4+4)", color: "#059669", highlight: true },
          "sta-tok-swiglu": { label: "Spacetime Token-Gate (sta-tok)", color: "#0d9488", highlight: true },
          "sta-swiglu": { label: "Spacetime Cl(3,1) (sta)", color: "#14b8a6", highlight: true },
          "std-swiglu": { label: "Standard GPT Baseline", color: "#64748b", highlight: false },
          "sta-full": { label: "Full Spacetime (Zero Act.)", color: "#7c3aed", highlight: false },
          "hybrid-swiglu": { label: "Shared-Q Hybrid (static)", color: "#d97706", highlight: false },
          "hybrid-tok-swiglu": { label: "Shared-Q Hybrid (token)", color: "#b45309", highlight: false },
        };

        titleEl.textContent = isCM
          ? `50M GPT on Code + Math + Web Prose (500M Tokens · ${rows.length} Arms)`
          : "50M GPT on FineWeb-Edu Web Textbooks (500M Tokens · 4 Arms)";
        subEl.textContent = "Validation Cross-Entropy Loss — LOWER is better (exact 51.5M iso-parameter runs on Colab L4)";

        const vals = rows.map((r) => (isCM ? r.valMix : r.valLoss));
        const lo = Math.floor((Math.min(...vals) - 0.008) * 100) / 100;
        const hi = Math.ceil((Math.max(...vals) + 0.006) * 100) / 100;
        const padL = 188, padR = 80, padT = 16, padB = 34;
        const plotW = W - padL - padR;
        const rowH = (H - padT - padB) / Math.max(1, rows.length);

        for (let t = 0; t <= 4; t++) {
          const val = lo + ((hi - lo) * t) / 4;
          const x = padL + (t / 4) * plotW;
          svg.appendChild(el("line", { x1: x, y1: padT, x2: x, y2: H - padB, stroke: "#e4e4e7", "stroke-dasharray": t ? "3 3" : "" }));
          svg.appendChild(el("text", { x, y: H - 15, "text-anchor": "middle", fill: "#71717a", "font-size": 9.5, "font-family": "JetBrains Mono, monospace" }, val.toFixed(2)));
        }
        svg.appendChild(el("text", { x: padL + plotW / 2, y: H - 2, "text-anchor": "middle", fill: "#a1a1aa", "font-size": 9 },
          `Zoomed scale (${lo.toFixed(2)}–${hi.toFixed(2)} Loss) · Lower = Better`));

        rows.forEach((r, i) => {
          const v = isCM ? r.valMix : r.valLoss;
          const m = P5_META[r.arm] || { label: r.arm, color: "#64748b", highlight: false };
          const cy = padT + i * rowH + rowH / 2;
          const bh = Math.min(22, rowH * 0.62);
          const bw = Math.max(8, ((v - lo) / Math.max(0.005, hi - lo)) * plotW);
          svg.appendChild(el("text", {
            x: padL - 10, y: cy + 4, "text-anchor": "end", fill: "#18181b",
            "font-size": 11, "font-weight": m.highlight ? "700" : "500",
          }, m.label));
          const rect = el("rect", {
            x: padL, y: cy - bh / 2, width: bw, height: bh, rx: 5,
            fill: m.color, opacity: m.highlight ? 0.94 : 0.76,
          });
          svg.appendChild(rect);
          svg.appendChild(el("text", {
            x: padL + bw + 7, y: cy + 4, fill: m.color,
            "font-size": 10.6, "font-weight": "700", "font-family": "JetBrains Mono, monospace",
          }, v.toFixed(4)));
        });

        notesEl.innerHTML = isCM
          ? `<div class="card-soft" style="margin-bottom:0.7rem;">
              <span class="badge-inline badge-indigo">#1 Overall Loss · 1D Token-Gating</span>
              <div style="font-size:0.88rem;color:var(--ink-2);">
                <strong>diag-tok-swiglu</strong> leads mix loss (<code>2.4890</code>: Code <code>1.2201</code>, Math <code>2.4959</code>), beating standard GPT (<code>2.5104</code>) across every domain.
              </div>
            </div>
            <div class="card-soft" style="margin-bottom:0.7rem;">
              <span class="badge-inline badge-teal">#1 Copying &amp; Syntax · Spacetime Token-Gating</span>
              <div style="font-size:0.88rem;color:var(--ink-2);">
                <strong>sta-tok-swiglu</strong> (<code>2.4996</code>) hits <strong>94.9%</strong> exact induction copy (#1) and <strong>100% (+3.17)</strong> Python syntax (#1), dynamically switching Copy vs. Compose per token.
              </div>
            </div>
            <div class="card-soft">
              <span class="badge-inline badge-amber">Gatekeeper Proof · Disjoint Head-Split (#8 → #3)</span>
              <div style="font-size:0.88rem;color:var(--ink-2);">
                Sharing one Query (<code>hybrid-tok</code>, <code>2.5136</code>, #8) crushed <code>G0</code> in half; splitting into 4 1D + 4 <code>Cl(3,1)</code> heads (<strong><code>headsplit-tok</code></strong>, <strong>2.4953</strong>) cured interference completely and jumped to <strong>#3</strong>!
              </div>
            </div>`
          : `<div class="card-soft" style="margin-bottom:0.7rem;">
              <span class="badge-inline badge-teal">Both Gated Architectures Beat Standard GPT</span>
              <div style="font-size:0.88rem;color:var(--ink-2);">
                <strong>diag-swiglu</strong> (<code>3.7153</code> / 41.07 PPL) and <strong>sta-swiglu</strong> (<code>3.7206</code> / 41.29 PPL) both crush standard GPT (<code>3.7449</code> / 42.30 PPL) at 96–98% speed!
              </div>
            </div>
            <div class="card-soft" style="margin-bottom:0.7rem;">
              <span class="badge-inline badge-indigo">Mechanistic Breakthrough (r = −0.89)</span>
              <div style="font-size:0.88rem;color:var(--ink-2);">
                In <strong>sta-swiglu</strong>, the 5 lowest-gate heads are literally the exact top-5 induction heads (<strong>86.1%</strong> copy acc vs <code>71.7%</code> std), with <strong>66.5%</strong> L0 energy in scalar identity <code>G0</code> and #1 final rank (<code>98.5</code>).
              </div>
            </div>
            <div class="card-soft">
              <span class="badge-inline badge-amber">Honest FFN Finding</span>
              <div style="font-size:0.88rem;color:var(--ink-2);">
                Activation-free <strong>sta-full</strong> (<code>3.7781</code>) trails SwiGLU FFN at 50M web scale—keeping SwiGLU in FFN + gated attention is the clear winning hybrid.
              </div>
            </div>`;
        return;
      }

      if (view === "tinystories") {
        const rows = ((DATA.phases && DATA.phases.phase4c_tinystories && DATA.phases.phase4c_tinystories.summary) || [])
          .filter((r) => r.bestValPpl)
          .slice()
          .sort((a, b) => a.bestValPpl.mean - b.bestValPpl.mean);

        titleEl.textContent = "English Children's Stories (TinyStories · 3.1M Params)";
        subEl.textContent = "Validation Perplexity — LOWER is better (zoomed axis to show real separation honestly)";

        const minV = Math.min(...rows.map((r) => r.bestValPpl.mean)) - 0.08;
        const maxV = Math.max(...rows.map((r) => r.bestValPpl.mean)) + 0.06;
        const lo = Math.floor(minV * 20) / 20;
        const hi = Math.ceil(maxV * 20) / 20;

        const padL = 166, padR = 96, padT = 16, padB = 34;
        const plotW = W - padL - padR;
        const rowH = (H - padT - padB) / Math.max(1, rows.length);

        const ticks = 4;
        for (let t = 0; t <= ticks; t++) {
          const val = lo + ((hi - lo) * t) / ticks;
          const x = padL + (t / ticks) * plotW;
          svg.appendChild(el("line", { x1: x, y1: padT, x2: x, y2: H - padB, stroke: "#e4e4e7", "stroke-dasharray": t ? "3 3" : "" }));
          svg.appendChild(el("text", { x, y: H - 15, "text-anchor": "middle", fill: "#71717a", "font-size": 9.5, "font-family": "JetBrains Mono, monospace" }, val.toFixed(2)));
        }
        svg.appendChild(el("text", { x: padL + plotW / 2, y: H - 2, "text-anchor": "middle", fill: "#a1a1aa", "font-size": 9 },
          `Zoomed scale (${lo.toFixed(2)}–${hi.toFixed(2)} PPL) · Lower = Better`));

        rows.forEach((r, i) => {
          const m = TS_META[r.arm] || { label: r.arm, color: "#64748b", highlight: false };
          const cy = padT + i * rowH + rowH / 2;
          const bh = Math.min(20, rowH * 0.62);
          const frac = (r.bestValPpl.mean - lo) / Math.max(0.01, hi - lo);
          const bw = Math.max(6, frac * plotW);

          svg.appendChild(el("text", {
            x: padL - 10, y: cy + 4, "text-anchor": "end", fill: "#18181b",
            "font-size": 11.2, "font-weight": m.highlight ? "700" : "500",
          }, m.label));

          const rect = el("rect", {
            x: padL, y: cy - bh / 2, width: bw, height: bh, rx: 5,
            fill: m.color, opacity: m.highlight ? 0.95 : 0.78,
          });
          rect.style.cursor = "pointer";
          rect.addEventListener("mousemove", (e) =>
            showTip(e, `${m.label}`, `Best Val PPL: <strong>${fmtMeanStd(r.bestValPpl, 2, false)}</strong><br>Params: ${r.params} · Throughput: ${r.tokPerSec ? Math.round(r.tokPerSec).toLocaleString() + " tok/s" : "—"}`)
          );
          rect.addEventListener("mouseleave", hideTip);
          svg.appendChild(rect);

          svg.appendChild(el("text", {
            x: padL + bw + 7, y: cy + 4, fill: m.color,
            "font-size": 11, "font-weight": "700", "font-family": "JetBrains Mono, monospace",
          }, fmtMeanStd(r.bestValPpl, 2, false)));
        });

        const best = rows[0];
        const std = rows.find((r) => r.arm.startsWith("std+"));
        const scram16 = rows.find((r) => r.arm.includes("scrambled-gate") && r.arm.includes("4,0"));
        const scram8 = rows.find((r) => r.arm.includes("scrambled-gate") && r.arm.includes("3,0"));
        const fullCl = rows.find((r) => r.arm.includes("dense-geoglu"));
        notesEl.innerHTML = `
          <div class="card-soft" style="margin-bottom:0.7rem;">
            <span class="badge-inline badge-teal">Winner</span>
            <div style="font-size:0.88rem;color:var(--ink-2);">
              <strong>${best ? (TS_META[best.arm] || { label: best.arm }).label : "Spacetime Cl(3,1)"}</strong> reached
              <strong>${best ? fmtMeanStd(best.bestValPpl, 2) : "6.33"} PPL</strong> — beating standard SwiGLU
              (<code>${std ? fmtMeanStd(std.bestValPpl, 2) : "6.41"}</code>) at the exact same 3.1M parameter budget.
            </div>
          </div>
          <div class="card-soft" style="margin-bottom:0.7rem;">
            <span class="badge-inline badge-indigo">Lie-Detector Control Check</span>
            <div style="font-size:0.88rem;color:var(--ink-2);">
              <strong>PASSED!</strong> Both Scrambled controls (16D: <code>${scram16 ? fmtMeanStd(scram16.bestValPpl, 2) : "6.38"}</code>, 8D: <code>${scram8 ? fmtMeanStd(scram8.bestValPpl, 2) : "6.40"}</code>)
              trailed ALL three Geometric models — proving true algebraic consistency helps even on natural English.
              And <strong>Full Spacetime</strong> (<code>${fullCl ? fmtMeanStd(fullCl.bestValPpl, 2) : "6.37"}</code>) runs with <strong>zero ReLU/GELU/SiLU</strong>!
            </div>
          </div>
          <div class="card-soft">
            <span class="badge-inline badge-amber">Honest Trade-off</span>
            <div style="font-size:0.88rem;color:var(--ink-2);">
              Notice the zoomed axis: on 3.1M-param children's stories, the perplexity gain is consistent (~0.05–0.10 PPL)
              rather than a 2× jump, and elementwise gated attention is also strong and fast.
            </div>
          </div>`;
      } else {
        const key = view === "s5" ? "s5_seq" : "oh_pose";
        const rows = ((DATA.phases && DATA.phases.phase4c_seq) || [])
          .filter((r) => r[key])
          .slice()
          .sort((a, b) => b[key].mean - a[key].mean);

        titleEl.textContent =
          view === "s5"
            ? "5-Card Shuffles Sequence Reasoning (S₅ · 158K Params)"
            : "3D Cube Rotations & Flips Chain (Oₕ · 158K Params)";
        subEl.textContent = "Test Accuracy across 3 independent seeds — HIGHER is better (full 0–100% scale)";

        const padL = 172, padR = 78, padT = 16, padB = 28;
        const plotW = W - padL - padR;
        const rowH = (H - padT - padB) / Math.max(1, rows.length);

        [0, 25, 50, 75, 100].forEach((p) => {
          const x = padL + (p / 100) * plotW;
          svg.appendChild(el("line", { x1: x, y1: padT, x2: x, y2: H - padB, stroke: "#e4e4e7", "stroke-dasharray": p ? "3 3" : "" }));
          svg.appendChild(el("text", { x, y: H - 10, "text-anchor": "middle", fill: "#71717a", "font-size": 9.5, "font-family": "JetBrains Mono, monospace" }, `${p}%`));
        });

        rows.forEach((r, i) => {
          const m = SEQ_META[r.arm] || { label: r.arm, color: "#64748b", highlight: false };
          const val = r[key];
          const pct = val.mean * 100;
          const cy = padT + i * rowH + rowH / 2;
          const bh = Math.min(19, rowH * 0.62);
          const bw = Math.max(4, (pct / 100) * plotW);

          svg.appendChild(el("text", {
            x: padL - 10, y: cy + 4, "text-anchor": "end", fill: "#18181b",
            "font-size": 11, "font-weight": m.highlight ? "700" : "500",
          }, m.label));

          const rect = el("rect", {
            x: padL, y: cy - bh / 2, width: bw, height: bh, rx: 5,
            fill: m.color, opacity: m.highlight ? 0.95 : 0.78,
          });
          rect.style.cursor = "pointer";
          rect.addEventListener("mousemove", (e) =>
            showTip(e, m.label, `Accuracy: <strong>${fmtMeanStd(val, 1, true)}</strong><br>Params: ${r.params.toLocaleString()} · Time: ${r.timeSec ? r.timeSec.toFixed(1) + "s" : "—"}`)
          );
          rect.addEventListener("mouseleave", hideTip);
          svg.appendChild(rect);

          svg.appendChild(el("text", {
            x: padL + bw + 7, y: cy + 4, fill: m.color,
            "font-size": 10.8, "font-weight": "700", "font-family": "JetBrains Mono, monospace",
          }, `${pct.toFixed(1)}%`));
        });

        const best = rows[0];
        const std = rows.find((r) => r.arm.startsWith("std "));
        const scram = rows.find((r) => r.arm.includes("scrambled-gate[Cl(4,0)]"));
        const gap = best && scram ? ((best[key].mean - scram[key].mean) * 100).toFixed(1) : "16.1";

        const controlBlock =
          view === "s5"
            ? `<div class="card-soft" style="margin-bottom:0.7rem;">
                <span class="badge-inline badge-indigo">Massive Associativity Gap</span>
                <div style="font-size:0.88rem;color:var(--ink-2);">
                  Scrambled Control (16D) actually drops <em>below</em> a standard Transformer
                  (<code>${scram ? fmtMeanStd(scram[key], 1, true) : "83.8%"}</code> vs <code>${std ? fmtMeanStd(std[key], 1, true) : "92.9%"}</code>) — a <strong>+${gap}%</strong> win
                  coming purely from consistent geometric chaining!
                </div>
              </div>`
            : `<div class="card-soft" style="margin-bottom:0.7rem;">
                <span class="badge-inline badge-indigo">Control Group Check (Honest Breakdown)</span>
                <div style="font-size:0.88rem;color:var(--ink-2);">
                  On 3D cube chains, cross-coordinate attention lifts both Geometric (<strong>99.9%–100.0%</strong>) and
                  Scrambled (<code>${scram ? fmtMeanStd(scram[key], 1, true) : "98.5%"}</code>) far above Standard Attention
                  (<code>${std ? fmtMeanStd(std[key], 1, true) : "82.6%"}</code>)—with Minkowski <code>Cl(3,1)</code> hitting
                  <strong>100.0% ± 0.1%</strong> at 3×–5× higher speed!
                </div>
              </div>`;

        notesEl.innerHTML = `
          <div class="card-soft" style="margin-bottom:0.7rem;">
            <span class="badge-inline badge-teal">Near-Perfect Mastery</span>
            <div style="font-size:0.88rem;color:var(--ink-2);">
              <strong>${best ? (SEQ_META[best.arm] || { label: best.arm }).label : "Spacetime Attn"}</strong> hits
              <strong>${best ? fmtMeanStd(best[key], 1, true) : "99.9%"}</strong> across 3 seeds
              (vs <code>${std ? fmtMeanStd(std[key], 1, true) : "92.9%"}</code> for a standard Transformer).
            </div>
          </div>
          ${controlBlock}
          <div class="card-soft">
            <span class="badge-inline badge-amber">Zero Extra Layers</span>
            <div style="font-size:0.88rem;color:var(--ink-2);">
              All models share the exact same 3-layer Transformer and ~158K weights. Adding 12 scalar blend sliders lets
              every head choose Compose mode on puzzles without sacrificing English copy heads.
            </div>
          </div>`;
      }
    }

    btns.forEach((b) => {
      b.addEventListener("click", () => {
        btns.forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        view = b.dataset.scoreView;
        render();
      });
    });

    render();
  }

  // --------------------------------------------------------------------------
  // NAVIGATION, SCROLL PROGRESS & KEYBOARD DECK CONTROLS
  // --------------------------------------------------------------------------
  function initNavigation() {
    const chapters = Array.from(document.querySelectorAll("section.chapter"));
    const pills = Array.from(document.querySelectorAll(".nav-pill"));
    const progressBar = document.getElementById("progress-bar");
    const counterEl = document.getElementById("ch-counter");
    const prevBtn = document.getElementById("prev-ch");
    const nextBtn = document.getElementById("next-ch");

    let activeIdx = 0;

    function setActive(idx) {
      activeIdx = Math.max(0, Math.min(chapters.length - 1, idx));
      const id = chapters[activeIdx].id;
      pills.forEach((p) => p.classList.toggle("active", p.getAttribute("href") === `#${id}`));
      if (counterEl) counterEl.textContent = `${activeIdx + 1} / ${chapters.length}`;
    }

    function goTo(idx) {
      const target = Math.max(0, Math.min(chapters.length - 1, idx));
      setActive(target);
      chapters[target].scrollIntoView({ behavior: "smooth", block: "start" });
    }

    if ("IntersectionObserver" in window) {
      const obs = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              const i = chapters.indexOf(entry.target);
              if (i >= 0) setActive(i);
            }
          });
        },
        { rootMargin: "-30% 0px -55% 0px", threshold: 0.01 }
      );
      chapters.forEach((ch) => obs.observe(ch));
    }

    window.addEventListener(
      "scroll",
      () => {
        if (!progressBar) return;
        const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
        const pct = Math.min(100, Math.max(0, (window.scrollY / maxScroll) * 100));
        progressBar.style.width = `${pct}%`;
      },
      { passive: true }
    );

    if (prevBtn) prevBtn.addEventListener("click", () => goTo(activeIdx - 1));
    if (nextBtn) nextBtn.addEventListener("click", () => goTo(activeIdx + 1));

    window.addEventListener("keydown", (e) => {
      if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
      if (e.key === "ArrowRight") {
        e.preventDefault();
        goTo(activeIdx + 1);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        goTo(activeIdx - 1);
      }
    });
  }

  // --------------------------------------------------------------------------
  // BOOT
  // --------------------------------------------------------------------------
  document.addEventListener("DOMContentLoaded", () => {
    renderHeroKpis();
    initCubeDemo();
    initAssocDemo();
    initWorldsExplorer();
    initSpacetimeSection();
    initAttentionSection();
    initScaleUpChapter();
    initScorecard();
    initNavigation();
  });
})();
