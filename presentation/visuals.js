/* ==========================================================================
   geometric-dnn — Interactive Mathematical Animations & Visuals
   ========================================================================== */

(function (global) {
  "use strict";

  const Visuals = {};

  function setupHiDPICanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(300, Math.round(rect.width));
    const h = Math.max(180, Math.round(rect.height));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  /* ------------------------------------------------------------------------
     1. HERO CANVAS: Cl(8,0) 256-Blade Multivector <-> 16x16 Real Matrix X*X
     ------------------------------------------------------------------------ */
  Visuals.initHeroCanvas = function (canvas) {
    if (!canvas) return;
    let rafId = null;
    let pointer = { x: -1, y: -1, active: false };
    let t0 = performance.now();

    const binomial = [1, 8, 28, 56, 70, 56, 28, 8, 1];
    // Precompute deterministic pseudo-weights for 256 blades and 16x16 matrix cells
    const bladePhases = Array.from({ length: 256 }, (_, i) => (i * 2.399963) % (Math.PI * 2));
    const gradeOfBlade = [];
    for (let b = 0; b < 256; b++) {
      let c = 0, x = b;
      while (x) { c += x & 1; x >>= 1; }
      gradeOfBlade.push(c);
    }

    canvas.addEventListener("mousemove", (e) => {
      const r = canvas.getBoundingClientRect();
      pointer = { x: e.clientX - r.left, y: e.clientY - r.top, active: true };
    });
    canvas.addEventListener("mouseleave", () => { pointer.active = false; });

    function draw(now) {
      const { ctx, w, h } = setupHiDPICanvas(canvas);
      const t = (now - t0) * 0.001;
      ctx.clearRect(0, 0, w, h);

      // Subtle background grid
      ctx.strokeStyle = "rgba(148, 163, 184, 0.045)";
      ctx.lineWidth = 1;
      for (let gx = 24; gx < w; gx += 28) {
        ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, h); ctx.stroke();
      }
      for (let gy = 24; gy < h; gy += 28) {
        ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke();
      }

      // Left cluster: 256 blades organized by grade 0..8 in vertical luminous columns
      const leftX = w * 0.07;
      const leftW = w * 0.34;
      const topY = h * 0.14;
      const usableH = h * 0.68;

      const gradeCountsSeen = new Array(9).fill(0);
      const bladePos = new Array(256);

      for (let b = 0; b < 256; b++) {
        const g = gradeOfBlade[b];
        const idxInGrade = gradeCountsSeen[g]++;
        const count = binomial[g];
        const colX = leftX + (g / 8) * leftW;
        // Pack tall grades into 2 sub-columns for clean spacing
        const cols = count > 30 ? 2 : 1;
        const rows = Math.ceil(count / cols);
        const rIdx = Math.floor(idxInGrade / cols);
        const cIdx = idxInGrade % cols;
        const spanH = Math.min(usableH, Math.max(24, rows * 5.2));
        const y = topY + (usableH - spanH) * 0.5 + (rows === 1 ? spanH * 0.5 : (rIdx / (rows - 1)) * spanH);
        const x = colX + (cols === 2 ? (cIdx - 0.5) * 5.5 : 0);
        bladePos[b] = { x, y, g };
      }

      // Right grid: 16x16 real matrix M_16(R)
      const matSize = Math.min(w * 0.36, h * 0.64);
      const matX = w * 0.58;
      const matY = topY + (usableH - matSize) * 0.5;
      const cell = matSize / 16;

      // Active row & column sweeping the geometric square X @ X
      let activeRow = Math.floor((t * 3.2) % 16);
      let activeCol = Math.floor((t * 0.75) % 16);
      if (pointer.active && pointer.x >= matX && pointer.x <= matX + matSize && pointer.y >= matY && pointer.y <= matY + matSize) {
        activeCol = Math.min(15, Math.max(0, Math.floor((pointer.x - matX) / cell)));
        activeRow = Math.min(15, Math.max(0, Math.floor((pointer.y - matY) / cell)));
      }

      // Draw animated Walsh-Hadamard / Pauli isomorphism ribbons between left & right
      const midX = (leftX + leftW + matX) * 0.5;
      for (let k = 0; k < 16; k++) {
        const bIdx = ((activeRow * 16 + k) ^ (activeCol * 7)) & 255;
        const bp = bladePos[bIdx];
        const tx = matX + (k + 0.5) * cell;
        const ty = matY + (activeRow + 0.5) * cell;
        const grad = ctx.createLinearGradient(bp.x, bp.y, tx, ty);
        grad.addColorStop(0, "rgba(34, 211, 238, 0.22)");
        grad.addColorStop(0.5, "rgba(167, 139, 250, 0.28)");
        grad.addColorStop(1, "rgba(34, 211, 238, 0.48)");
        ctx.strokeStyle = grad;
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.moveTo(bp.x, bp.y);
        ctx.bezierCurveTo(midX, bp.y, midX, ty, tx, ty);
        ctx.stroke();

        // Flowing photon pulse along the curve
        const u = (t * 0.9 + k * 0.0625) % 1;
        const omt = 1 - u;
        const px = omt * omt * omt * bp.x + 3 * omt * omt * u * midX + 3 * omt * u * u * midX + u * u * u * tx;
        const py = omt * omt * omt * bp.y + 3 * omt * omt * u * bp.y + 3 * omt * u * u * ty + u * u * u * ty;
        ctx.fillStyle = "rgba(34, 211, 238, 0.95)";
        ctx.beginPath();
        ctx.arc(px, py, 1.8, 0, Math.PI * 2);
        ctx.fill();
      }

      // Draw 256 blades
      for (let b = 0; b < 256; b++) {
        const bp = bladePos[b];
        const energy = 0.45 + 0.55 * Math.sin(t * 2.1 + bladePhases[b]);
        const isMid = bp.g === 3 || bp.g === 4 || bp.g === 5;
        ctx.fillStyle = isMid
          ? `rgba(34, 211, 238, ${0.28 + 0.55 * energy})`
          : `rgba(167, 139, 250, ${0.25 + 0.55 * energy})`;
        ctx.beginPath();
        ctx.arc(bp.x, bp.y, 1.7 + energy * 0.7, 0, Math.PI * 2);
        ctx.fill();
      }

      // Labels above left & right
      ctx.font = '600 11px "JetBrains Mono", monospace';
      ctx.fillStyle = "#8fa1be";
      ctx.textAlign = "center";
      ctx.fillText("Cl(8, 0) · 256 Blades (Grades 0–8)", leftX + leftW * 0.5, topY - 12);
      ctx.fillText("M₁₆(ℝ) · Matrix Form X @ X", matX + matSize * 0.5, topY - 12);

      // Center isomorphism badge
      ctx.fillStyle = "rgba(15, 22, 40, 0.9)";
      ctx.strokeStyle = "rgba(34, 211, 238, 0.45)";
      ctx.lineWidth = 1;
      const bw = 72, bh = 26;
      const bx = midX - bw / 2, by = topY + usableH * 0.5 - bh / 2;
      ctx.beginPath();
      ctx.roundRect(bx, by, bw, bh, 8);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#22d3ee";
      ctx.font = '600 10.5px "JetBrains Mono", monospace';
      ctx.fillText("WHT ≅ Φ", midX, by + 16.5);

      // Draw 16x16 matrix cells
      for (let r = 0; r < 16; r++) {
        for (let c = 0; c < 16; c++) {
          const x = matX + c * cell;
          const y = matY + r * cell;
          const v = Math.sin(t * 1.4 + r * 0.55 + c * 0.45) * Math.cos(t * 0.8 + (r ^ c) * 0.35);
          const inRow = r === activeRow;
          const inCol = c === activeCol;
          if (inRow && inCol) {
            ctx.fillStyle = "#f59e0b";
          } else if (inRow) {
            ctx.fillStyle = `rgba(34, 211, 238, ${0.42 + 0.4 * Math.abs(v)})`;
          } else if (inCol) {
            ctx.fillStyle = `rgba(167, 139, 250, ${0.42 + 0.4 * Math.abs(v)})`;
          } else {
            ctx.fillStyle = v >= 0
              ? `rgba(34, 211, 238, ${0.08 + 0.22 * v})`
              : `rgba(167, 139, 250, ${0.08 + 0.22 * -v})`;
          }
          ctx.fillRect(x + 0.7, y + 0.7, cell - 1.4, cell - 1.4);
        }
      }

      // Highlight border around active row & col
      ctx.strokeStyle = "rgba(34, 211, 238, 0.8)";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(matX, matY + activeRow * cell, matSize, cell);
      ctx.strokeStyle = "rgba(167, 139, 250, 0.8)";
      ctx.strokeRect(matX + activeCol * cell, matY, cell, matSize);

      // Outer border of matrix
      ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
      ctx.lineWidth = 1;
      ctx.strokeRect(matX, matY, matSize, matSize);

      // Update caption target cell if present
      const cap = document.getElementById("hero-cell-readout");
      if (cap) {
        cap.textContent = `(X·X)[${activeRow},${activeCol}] = Σₖ X[${activeRow},k] X[k,${activeCol}]`;
      }

      rafId = requestAnimationFrame(draw);
    }

    rafId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(rafId);
  };

  /* ------------------------------------------------------------------------
     2. BLADE MULTIPLICATION & REORDERING SIGN PLAYGROUND (mirrors blades.py)
     ------------------------------------------------------------------------ */
  function bladeToList(mask, n = 4) {
    const out = [];
    for (let i = 0; i < n; i++) {
      if ((mask >> i) & 1) out.push(i + 1);
    }
    return out;
  }

  function bladeToStr(mask, n = 4) {
    if (mask === 0) return "1";
    return bladeToList(mask, n).map((g) => `e${g}`).join("");
  }

  function computeReorderSteps(maskA, maskB) {
    // Trace bubble-sort swaps + cancellations of e_A e_B in Cl(4, 0)
    const seq = [
      ...bladeToList(maskA).map((g) => ({ g, src: "A" })),
      ...bladeToList(maskB).map((g) => ({ g, src: "B" })),
    ];
    const steps = [{ seq: seq.map((x) => ({ ...x })), sign: 1, event: "Concatenate eₐ · eᵦ", swapIdx: -1, cancelPair: -1 }];
    let cur = seq.map((x) => ({ ...x }));
    let sign = 1;

    // Sort adjacent out-of-order factors and cancel identical adjacent factors
    let changed = true;
    while (changed) {
      changed = false;
      // First cancel any identical adjacent pair (e_i e_i = +1)
      for (let i = 0; i < cur.length - 1; i++) {
        if (cur[i].g === cur[i + 1].g) {
          const g = cur[i].g;
          steps.push({ seq: cur.map((x) => ({ ...x })), sign, event: `Annihilate e${g}·e${g} = +1`, swapIdx: -1, cancelPair: i });
          cur.splice(i, 2);
          steps.push({ seq: cur.map((x) => ({ ...x })), sign, event: `After e${g}² = +1`, swapIdx: -1, cancelPair: -1 });
          changed = true;
          break;
        }
      }
      if (changed) continue;
      // Otherwise swap first adjacent inversion (e_j e_i = -e_i e_j for j > i)
      for (let i = 0; i < cur.length - 1; i++) {
        if (cur[i].g > cur[i + 1].g) {
          const leftG = cur[i].g, rightG = cur[i + 1].g;
          steps.push({ seq: cur.map((x) => ({ ...x })), sign, event: `Anticommute e${leftG}e${rightG} = −e${rightG}e${leftG}`, swapIdx: i, cancelPair: -1 });
          const tmp = cur[i];
          cur[i] = cur[i + 1];
          cur[i + 1] = tmp;
          sign = -sign;
          steps.push({ seq: cur.map((x) => ({ ...x })), sign, event: `Sign flips → ${sign > 0 ? "+1" : "−1"}`, swapIdx: -1, cancelPair: -1 });
          changed = true;
          break;
        }
      }
    }
    return { steps, finalSign: sign, finalMask: maskA ^ maskB };
  }

  Visuals.initBladePlayground = function () {
    const canvas = document.getElementById("blade-playground-canvas");
    const chipsA = document.getElementById("blade-a-chips");
    const chipsB = document.getElementById("blade-b-chips");
    const resultEl = document.getElementById("blade-result-formula");
    const bitEl = document.getElementById("blade-bitmask-formula");
    const replayBtn = document.getElementById("blade-replay-btn");
    if (!canvas || !chipsA || !chipsB) return;

    let maskA = 0b0101; // e1 e3
    let maskB = 0b0110; // e2 e3
    let anim = computeReorderSteps(maskA, maskB);
    let stepIdx = 0;
    let stepTimer = 0;
    let lastNow = performance.now();

    function rebuild() {
      anim = computeReorderSteps(maskA, maskB);
      stepIdx = 0;
      stepTimer = 0;
      const signStr = anim.finalSign > 0 ? "+" : "−";
      if (resultEl) {
        resultEl.innerHTML = `<span class="math-accent">${bladeToStr(maskA)}</span> · <span class="math-violet">${bladeToStr(maskB)}</span> = <span class="${anim.finalSign > 0 ? "math-accent" : "math-amber"}">${signStr}${bladeToStr(anim.finalMask)}</span>`;
      }
      if (bitEl) {
        const binA = maskA.toString(2).padStart(4, "0");
        const binB = maskB.toString(2).padStart(4, "0");
        const binX = anim.finalMask.toString(2).padStart(4, "0");
        bitEl.textContent = `bitmask: 0b${binA} ⊕ 0b${binB} = 0b${binX}  |  reorder_sign = ${anim.finalSign > 0 ? "+1" : "-1"}`;
      }
      renderChips();
    }

    function renderChips() {
      chipsA.innerHTML = "";
      chipsB.innerHTML = "";
      for (let i = 0; i < 4; i++) {
        const ba = document.createElement("button");
        ba.className = "gen-chip" + ((maskA >> i) & 1 ? " on-a" : "");
        ba.textContent = `e${i + 1}`;
        ba.onclick = () => { maskA ^= 1 << i; rebuild(); };
        chipsA.appendChild(ba);

        const bb = document.createElement("button");
        bb.className = "gen-chip" + ((maskB >> i) & 1 ? " on-b" : "");
        bb.textContent = `e${i + 1}`;
        bb.onclick = () => { maskB ^= 1 << i; rebuild(); };
        chipsB.appendChild(bb);
      }
    }

    document.querySelectorAll("[data-blade-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const [a, b] = btn.dataset.bladePreset.split(",").map((s) => parseInt(s, 2));
        maskA = a;
        maskB = b;
        rebuild();
      });
    });

    if (replayBtn) {
      replayBtn.addEventListener("click", () => { stepIdx = 0; stepTimer = 0; });
    }

    rebuild();

    function draw(now) {
      const dt = Math.min(0.05, (now - lastNow) * 0.001);
      lastNow = now;
      stepTimer += dt;
      const stepDur = 0.85;
      if (stepTimer >= stepDur) {
        stepTimer = 0;
        if (stepIdx < anim.steps.length - 1) stepIdx++;
      }

      const { ctx, w, h } = setupHiDPICanvas(canvas);
      ctx.clearRect(0, 0, w, h);

      const st = anim.steps[stepIdx];
      const frac = Math.min(1, stepTimer / stepDur);

      // Progress pills at top
      const nSteps = anim.steps.length;
      const pillW = Math.min(28, (w - 40) / Math.max(1, nSteps) - 4);
      const totalPW = nSteps * (pillW + 4) - 4;
      const startPX = (w - totalPW) * 0.5;
      for (let i = 0; i < nSteps; i++) {
        ctx.fillStyle = i <= stepIdx ? "#22d3ee" : "rgba(148,163,184,0.2)";
        ctx.beginPath();
        ctx.roundRect(startPX + i * (pillW + 4), 14, pillW, 4, 2);
        ctx.fill();
      }

      // Sign badge + generator sequence with guaranteed non-overlapping gap
      const signCol = st.sign > 0 ? "#22d3ee" : "#f59e0b";
      const cy = h * 0.54;
      const items = st.seq;
      const boxW = Math.min(52, Math.max(38, (w - 130) / Math.max(1, items.length) - 10));
      const gap = Math.min(12, Math.max(6, boxW * 0.22));
      const seqW = items.length === 0 ? 62 : items.length * (boxW + gap) - gap;
      const signDia = 42;
      const signGap = 32;
      const groupW = signDia + signGap + seqW;
      const groupLeft = Math.max(14, (w - groupW) * 0.5);
      const sx = groupLeft + signDia * 0.5;
      const startX = groupLeft + signDia + signGap;

      // Sign circle to left of sequence
      ctx.fillStyle = st.sign > 0 ? "rgba(34,211,238,0.14)" : "rgba(245,158,11,0.16)";
      ctx.strokeStyle = signCol;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(sx, cy, signDia * 0.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = signCol;
      ctx.font = '700 16px "JetBrains Mono", monospace';
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(st.sign > 0 ? "+1" : "−1", sx, cy);

      // Multiplication dot between sign badge and blade factors
      ctx.fillStyle = "#64748b";
      ctx.font = '700 18px "JetBrains Mono", monospace';
      ctx.fillText("·", groupLeft + signDia + signGap * 0.5, cy);

      if (items.length === 0) {
        // Pure scalar 1
        ctx.fillStyle = "rgba(34,211,238,0.12)";
        ctx.strokeStyle = "rgba(34,211,238,0.6)";
        ctx.beginPath();
        ctx.roundRect(startX, cy - 24, 62, 48, 10);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#eef3fb";
        ctx.font = '700 18px "JetBrains Mono", monospace';
        ctx.fillText("1", startX + 31, cy);
      } else {
        for (let i = 0; i < items.length; i++) {
          let x = startX + i * (boxW + gap);
          let y = cy - 24;
          let alpha = 1;

          // Animate swap arc
          if (st.swapIdx === i) {
            const p = Math.sin(frac * Math.PI * 0.5);
            x += (boxW + gap) * p;
            y -= Math.sin(frac * Math.PI) * 26;
          } else if (st.swapIdx === i - 1) {
            const p = Math.sin(frac * Math.PI * 0.5);
            x -= (boxW + gap) * p;
            y += Math.sin(frac * Math.PI) * 26;
          }

          // Animate annihilation glow
          const isCancel = st.cancelPair === i || st.cancelPair === i - 1;
          if (isCancel) {
            alpha = 1 - 0.55 * frac;
          }

          const col = items[i].src === "A" ? "#22d3ee" : "#a78bfa";
          ctx.save();
          ctx.globalAlpha = alpha;
          ctx.fillStyle = isCancel
            ? "rgba(52, 211, 153, 0.24)"
            : (items[i].src === "A" ? "rgba(34,211,238,0.14)" : "rgba(167,139,250,0.14)");
          ctx.strokeStyle = isCancel ? "#34d399" : col;
          ctx.lineWidth = isCancel ? 2.2 : 1.5;
          ctx.beginPath();
          ctx.roundRect(x, y, boxW, 48, 10);
          ctx.fill();
          ctx.stroke();

          ctx.fillStyle = "#eef3fb";
          ctx.font = '700 17px "JetBrains Mono", monospace';
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(`e${items[i].g}`, x + boxW / 2, y + 24);
          ctx.restore();
        }

        // Draw swap label badge if swapping
        if (st.swapIdx >= 0) {
          const midSwapX = startX + st.swapIdx * (boxW + gap) + boxW + gap / 2;
          ctx.fillStyle = "#f59e0b";
          ctx.font = '700 12px "JetBrains Mono", monospace';
          ctx.textAlign = "center";
          ctx.fillText("× (−1) swap", midSwapX, cy - 58);
        }
        if (st.cancelPair >= 0) {
          const midCX = startX + st.cancelPair * (boxW + gap) + boxW + gap / 2;
          ctx.fillStyle = "#34d399";
          ctx.font = '700 12px "JetBrains Mono", monospace';
          ctx.textAlign = "center";
          ctx.fillText("eᵢ² = +1 cancel", midCX, cy - 42);
        }
      }

      // Bottom narration banner
      ctx.fillStyle = "#b4c2d9";
      ctx.font = '500 12.5px "JetBrains Mono", monospace';
      ctx.textAlign = "center";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(`Step ${stepIdx + 1}/${nSteps}: ${st.event}`, w * 0.5, h - 18);

      requestAnimationFrame(draw);
    }

    requestAnimationFrame(draw);
  };

  /* ------------------------------------------------------------------------
     3. MATRIX KERNEL PIPELINE & COMPLEXITY SCALING CHART
     ------------------------------------------------------------------------ */
  Visuals.initMatrixKernelViz = function () {
    const svg = document.getElementById("complexity-svg");
    if (!svg) return;

    const ns = [2, 4, 6, 8, 10, 12, 14];
    const W = 560, H = 285;
    const pad = { l: 62, r: 24, t: 46, b: 42 };
    const iw = W - pad.l - pad.r;
    const ih = H - pad.t - pad.b;

    const curves = [
      { id: "cayley", name: "Cayley O(8ⁿ)", color: "#fb7185", fn: (n) => Math.pow(8, n), maxN: 8 },
      { id: "regular", name: "Regular / Dense O(4ⁿ)", color: "#a78bfa", fn: (n) => Math.pow(4, n), maxN: 14 },
      { id: "matrix", name: "MatrixKernel O(8ⁿ/²)", color: "#22d3ee", fn: (n) => Math.pow(8, n / 2), maxN: 14 },
    ];

    const minLog = 1; // 10^1
    const maxLog = 9; // 10^9
    const xOf = (n) => pad.l + ((n - 2) / 12) * iw;
    const yOf = (val) => {
      const lv = Math.log10(Math.max(10, val));
      const clamped = Math.min(maxLog, Math.max(minLog, lv));
      return pad.t + ih - ((clamped - minLog) / (maxLog - minLog)) * ih;
    };

    let html = `<rect x="0" y="0" width="${W}" height="${H}" fill="transparent"/>`;

    // Crisp top legend identifying all 3 curves
    let lx = pad.l;
    curves.forEach((c) => {
      html += `<line x1="${lx}" y1="13" x2="${lx + 14}" y2="13" stroke="${c.color}" stroke-width="2.6" stroke-linecap="round"/>`;
      html += `<text x="${lx + 19}" y="16.5" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9.5">${c.name}</text>`;
      lx += c.name.length * 6.1 + 30;
    });

    // Horizontal log gridlines
    for (let p = 2; p <= 8; p += 2) {
      const y = yOf(Math.pow(10, p));
      html += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="rgba(148,163,184,0.12)" stroke-dasharray="3,4"/>`;
      html += `<text x="${pad.l - 8}" y="${y + 4}" text-anchor="end" fill="#7c8ea8" font-family="JetBrains Mono,monospace" font-size="10">10^${p}</text>`;
    }

    // Highlight n=8 (M_16(R)) and n=10 (M_32(R)) cleanly without horizontal collision
    [
      { n: 8, label: "M₁₆(ℝ)", dx: -4 },
      { n: 10, label: "M₃₂(ℝ)", dx: 4 },
    ].forEach(({ n, label, dx }) => {
      const x = xOf(n);
      html += `<line x1="${x}" y1="${pad.t}" x2="${x}" y2="${H - pad.b}" stroke="rgba(34,211,238,0.28)" stroke-dasharray="2,3"/>`;
      html += `<text x="${x + dx}" y="${pad.t - 8}" text-anchor="middle" fill="#22d3ee" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="600">${label}</text>`;
    });

    // X-axis ticks
    ns.forEach((n) => {
      const x = xOf(n);
      html += `<text x="${x}" y="${H - pad.b + 16}" text-anchor="middle" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="10">n=${n}</text>`;
      html += `<text x="${x}" y="${H - pad.b + 29}" text-anchor="middle" fill="#64748b" font-family="JetBrains Mono,monospace" font-size="8.5">N=${1 << n}</text>`;
    });

    // Curves
    curves.forEach((c) => {
      const pts = ns.filter((n) => n <= c.maxN).map((n) => [xOf(n), yOf(c.fn(n)), n, c.fn(n)]);
      const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
      html += `<path d="${d}" fill="none" stroke="${c.color}" stroke-width="2.5" stroke-linecap="round"/>`;
      pts.forEach(([x, y, n, val]) => {
        html += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4" fill="#060911" stroke="${c.color}" stroke-width="2"
          data-tip-title="${c.name}" data-tip-body="n = ${n} (width N = ${(1 << n).toLocaleString()})<br>Ops per product ≈ <strong>${Math.round(val).toLocaleString()}</strong>"/>`;
      });
    });

    // Clean vertical speedup callout in the open space at n=12 (64x gap between Regular and MatrixKernel)
    const x12 = xOf(12);
    const yReg12 = yOf(Math.pow(4, 12));
    const yMat12 = yOf(Math.pow(8, 6));
    const midY12 = (yReg12 + yMat12) * 0.5;
    html += `<line x1="${x12}" y1="${yReg12 + 7}" x2="${x12}" y2="${yMat12 - 7}" stroke="#34d399" stroke-width="1.6" stroke-dasharray="3,2"/>`;
    html += `<rect x="${x12 - 42}" y="${midY12 - 10}" width="84" height="19" rx="5" fill="#060911" stroke="rgba(52,211,153,0.55)" stroke-width="1"/>`;
    html += `<text x="${x12}" y="${midY12 + 3.5}" text-anchor="middle" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="700">64× fewer ops</text>`;

    // Y-axis label
    html += `<text transform="rotate(-90)" x="${-(pad.t + ih / 2)}" y="14" text-anchor="middle" fill="#7c8ea8" font-family="JetBrains Mono,monospace" font-size="10">FLOPs / product (log₁₀)</text>`;

    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = html;
  };

  /* ------------------------------------------------------------------------
     4. INTERACTIVE ARCHITECTURE & LIVE BLOCK ANIMATOR
     ------------------------------------------------------------------------ */
  Visuals.initArchitectureAnimator = function (canvas, getActiveArm) {
    if (!canvas) return;
    const t0 = performance.now();
    // Deterministic scrambled signs for 8x8 visual grid
    const scrambledSigns = Array.from({ length: 64 }, (_, i) => ((Math.sin(i * 12.9898 + 78.233) * 43758.5453) % 1) > 0.5 ? 1 : -1);

    function draw(now) {
      const { ctx, w, h } = setupHiDPICanvas(canvas);
      const t = (now - t0) * 0.001;
      const arm = getActiveArm();
      ctx.clearRect(0, 0, w, h);

      const armColors = {
        gsquare: "#22d3ee",
        scrambled: "#f59e0b",
        square: "#a78bfa",
        relu: "#fb7185",
      };
      const accent = armColors[arm] || "#34d399";

      // Layout columns across width
      const xIn = w * 0.09;
      const xSum = w * 0.25;
      const blockX = w * 0.35;
      const blockW = w * 0.34;
      const blockY = h * 0.14;
      const blockH = h * 0.72;
      const xUnemb = w * 0.79;
      const xOut = w * 0.92;
      const midY = h * 0.5;

      // Helper for boxes
      function drawNode(cx, cy, bw, bh, title, sub, strokeCol) {
        ctx.fillStyle = "rgba(15, 22, 40, 0.92)";
        ctx.strokeStyle = strokeCol || "rgba(148, 163, 184, 0.32)";
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.roundRect(cx - bw / 2, cy - bh / 2, bw, bh, 10);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#eef3fb";
        ctx.font = '600 11.5px "JetBrains Mono", monospace';
        ctx.textAlign = "center";
        ctx.fillText(title, cx, cy - 3);
        if (sub) {
          ctx.fillStyle = "#8fa1be";
          ctx.font = '400 9.5px "JetBrains Mono", monospace';
          ctx.fillText(sub, cx, cy + 12);
        }
      }

      // Wires + traveling packets
      function drawWire(x1, y1, x2, y2, col, phaseShift) {
        ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.bezierCurveTo((x1 + x2) / 2, y1, (x1 + x2) / 2, y2, x2, y2);
        ctx.stroke();

        const u = (t * 0.65 + phaseShift) % 1;
        const omt = 1 - u;
        const mx = (x1 + x2) / 2;
        const px = omt * omt * omt * x1 + 3 * omt * omt * u * mx + 3 * omt * u * u * mx + u * u * u * x2;
        const py = omt * omt * omt * y1 + 3 * omt * omt * u * y1 + 3 * omt * u * u * y2 + u * u * u * y2;
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(px, py, 3, 0, Math.PI * 2);
        ctx.fill();
      }

      // Draw connections
      drawWire(xIn + 46, midY - 62, xSum - 24, midY, "#22d3ee", 0.0);
      drawWire(xIn + 46, midY + 62, xSum - 24, midY, "#a78bfa", 0.35);
      drawWire(xSum + 24, midY, blockX, midY, accent, 0.18);
      drawWire(blockX + blockW, midY, xUnemb - 42, midY, accent, 0.55);
      drawWire(xUnemb + 42, midY, xOut - 34, midY, "#34d399", 0.8);

      // Token embeddings & sum
      drawNode(xIn, midY - 62, 92, 44, "Eₐ[a]", "∈ ℝ²⁵⁶", "rgba(34,211,238,0.5)");
      drawNode(xIn, midY + 62, 92, 44, "E_b[b]", "∈ ℝ²⁵⁶", "rgba(167,139,250,0.5)");

      // Sum circle
      ctx.fillStyle = "rgba(15, 22, 40, 0.95)";
      ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(xSum, midY, 22, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#eef3fb";
      ctx.font = '700 18px "JetBrains Mono", monospace';
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("+", xSum, midY);
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = "#8fa1be";
      ctx.font = '500 9.5px "JetBrains Mono", monospace';
      ctx.fillText("h = Eₐ + E_b", xSum, midY + 38);

      // Unembed & Output
      drawNode(xUnemb, midY, 84, 48, "U", "256 → |G|", "rgba(148,163,184,0.4)");
      drawNode(xOut, midY, 68, 48, "a·b", "Logits", "rgba(52,211,153,0.55)");

      // INTERCHANGEABLE BLOCK CONTAINER
      ctx.fillStyle = "rgba(11, 16, 29, 0.95)";
      ctx.strokeStyle = accent;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.roundRect(blockX, blockY, blockW, blockH, 14);
      ctx.fill();
      ctx.stroke();

      // Header inside block
      ctx.fillStyle = accent;
      ctx.font = '700 11px "JetBrains Mono", monospace';
      ctx.textAlign = "center";
      const headerLabel = {
        gsquare: "BLOCK: gsquare  (X · X / √16)",
        scrambled: "BLOCK: scrambled  (Σₖ sᵢⱼₖ Xᵢₖ Xₖⱼ)",
        square: "BLOCK: square  (hᵢ ↦ hᵢ²)",
        relu: "BLOCK: relu  (hᵢ ↦ max(0, hᵢ))",
      }[arm] || `BLOCK: ${arm}`;
      ctx.fillText(headerLabel, blockX + blockW * 0.5, blockY + 20);

      // Inner animation region
      const inX = blockX + 18;
      const inY = blockY + 34;
      const inW = blockW - 36;
      const inH = blockH - 64;

      if (arm === "relu" || arm === "square") {
        // 12 independent horizontal lanes — zero cross-coordinate interaction!
        const lanes = 10;
        const stepY = inH / (lanes - 1);
        for (let i = 0; i < lanes; i++) {
          const ly = inY + i * stepY;
          const val = Math.sin(t * 2.2 + i * 0.9);
          const outVal = arm === "relu" ? Math.max(0, val) : val * val;
          const clamped = arm === "relu" && val < 0;

          // Left input bar
          ctx.strokeStyle = "rgba(148, 163, 184, 0.2)";
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(inX, ly);
          ctx.lineTo(inX + inW, ly);
          ctx.stroke();

          // Gate icon in middle
          const gx = inX + inW * 0.5;
          ctx.fillStyle = clamped ? "rgba(251,113,133,0.18)" : (arm === "relu" ? "rgba(251,113,133,0.75)" : "rgba(167,139,250,0.85)");
          ctx.beginPath();
          ctx.arc(gx, ly, 4.2, 0, Math.PI * 2);
          ctx.fill();

          // Moving input pulse
          const pIn = (t * 0.9 + i * 0.11) % 1;
          if (pIn < 0.5) {
            const px = inX + pIn * inW;
            ctx.fillStyle = val >= 0 ? "#22d3ee" : "#fb7185";
            ctx.beginPath(); ctx.arc(px, ly, 2.8, 0, Math.PI * 2); ctx.fill();
          } else if (!clamped) {
            const px = inX + pIn * inW;
            ctx.fillStyle = accent;
            ctx.beginPath(); ctx.arc(px, ly, 2.4 + outVal * 2.2, 0, Math.PI * 2); ctx.fill();
          }
        }
        ctx.fillStyle = "#8fa1be";
        ctx.font = '500 10px "JetBrains Mono", monospace';
        ctx.textAlign = "center";
        ctx.fillText(
          arm === "relu" ? "256 isolated lanes · no coordinate mixing" : "256 isolated lanes · commutative 2aᵢbᵢ only",
          blockX + blockW * 0.5,
          blockY + blockH - 11
        );
      } else {
        // gsquare or scrambled: 8x8 visual representation of the 16x16 matrix product
        const gSize = Math.min(inW * 0.42, inH * 0.88);
        const cell = gSize / 8;
        const leftGX = blockX + blockW * 0.27 - gSize * 0.5;
        const rightGX = blockX + blockW * 0.73 - gSize * 0.5;
        const gy = inY + (inH - gSize) * 0.5;

        const aRow = Math.floor((t * 2.5) % 8);
        const aCol = Math.floor((t * 0.65) % 8);
        const kStep = Math.floor((t * 8) % 8);

        for (let r = 0; r < 8; r++) {
          for (let c = 0; c < 8; c++) {
            const isActiveA = r === aRow;
            const isActiveB = c === aCol;
            const isK = (isActiveA && c === kStep) || (isActiveB && r === kStep);

            // Left matrix X
            ctx.fillStyle = isActiveA && c === kStep
              ? "#ffffff"
              : isActiveA
                ? "rgba(34, 211, 238, 0.55)"
                : "rgba(34, 211, 238, 0.14)";
            ctx.fillRect(leftGX + c * cell + 0.8, gy + r * cell + 0.8, cell - 1.6, cell - 1.6);

            // Right matrix X (or scrambled signs)
            const sgn = scrambledSigns[(r * 8 + c) & 63];
            if (arm === "scrambled" && isActiveB) {
              ctx.fillStyle = r === kStep
                ? (sgn > 0 ? "#34d399" : "#fb7185")
                : (sgn > 0 ? "rgba(245,158,11,0.58)" : "rgba(251,113,133,0.48)");
            } else {
              ctx.fillStyle = isActiveB && r === kStep
                ? "#ffffff"
                : isActiveB
                  ? "rgba(167, 139, 250, 0.58)"
                  : "rgba(167, 139, 250, 0.14)";
            }
            ctx.fillRect(rightGX + c * cell + 0.8, gy + r * cell + 0.8, cell - 1.6, cell - 1.6);
          }
        }

        // Center operator symbol
        ctx.fillStyle = accent;
        ctx.font = '700 15px "JetBrains Mono", monospace';
        ctx.textAlign = "center";
        ctx.fillText(arm === "scrambled" ? "⊗±" : "×", blockX + blockW * 0.5, gy + gSize * 0.5 + 5);

        if (arm === "scrambled") {
          const sgn = scrambledSigns[(aRow * 8 + kStep) & 63];
          ctx.fillStyle = sgn > 0 ? "#34d399" : "#fb7185";
          ctx.font = '700 10px "JetBrains Mono", monospace';
          ctx.fillText(`s = ${sgn > 0 ? "+1" : "−1"}`, blockX + blockW * 0.5, gy + gSize * 0.5 + 22);
        }

        ctx.fillStyle = "#8fa1be";
        ctx.font = '500 10px "JetBrains Mono", monospace';
        ctx.fillText(
          arm === "scrambled"
            ? "Same 4,096 bilinear taps · random ±1 breaks associativity"
            : "Associative XₐX_b + X_bXₐ · native matrix irreps",
          blockX + blockW * 0.5,
          blockY + blockH - 11
        );
      }

      requestAnimationFrame(draw);
    }

    requestAnimationFrame(draw);
  };

  /* ------------------------------------------------------------------------
     5. EXACT FINITE GROUP CAYLEY TABLE GENERATOR & CANVAS RENDERER
     ------------------------------------------------------------------------ */
  const cayleyCache = {};

  function buildCayley(taskName) {
    if (cayleyCache[taskName]) return cayleyCache[taskName];
    let n = 0;
    let table = null;

    if (taskName === "modadd") {
      n = 113;
      table = new Uint8Array(n * n);
      for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) table[a * n + b] = (a + b) % n;
    } else if (taskName === "z11xz11") {
      n = 121;
      table = new Uint8Array(n * n);
      for (let a = 0; a < n; a++) {
        const ai = Math.floor(a / 11), aj = a % 11;
        for (let b = 0; b < n; b++) {
          const bi = Math.floor(b / 11), bj = b % 11;
          table[a * n + b] = 11 * ((ai + bi) % 11) + ((aj + bj) % 11);
        }
      }
    } else if (taskName === "d60") {
      n = 120;
      table = new Uint8Array(n * n);
      for (let x = 0; x < n; x++) {
        const xi = x % 60, xa = Math.floor(x / 60);
        for (let y = 0; y < n; y++) {
          const yi = y % 60, ya = Math.floor(y / 60);
          const turn = ((xi + (1 - 2 * xa) * yi) % 60 + 60) % 60;
          table[x * n + y] = turn + 60 * (xa ^ ya);
        }
      }
    } else if (taskName === "z37k3" || taskName === "z29k4" || taskName === "z19k6") {
      const [p, k] = taskName.slice(1).split("k").map(Number);
      n = p * k;
      // Find smallest residue g of exact multiplicative order k mod p
      const modPow = (base, exp, mod) => {
        let res = 1;
        for (let i = 0; i < exp; i++) res = (res * base) % mod;
        return res;
      };
      let g = 1;
      for (let cand = 1; cand < p; cand++) {
        if (modPow(cand, k, p) === 1) {
          let ok = true;
          for (let j = 1; j < k; j++) if (modPow(cand, j, p) === 1) { ok = false; break; }
          if (ok) { g = cand; break; }
        }
      }
      const powers = Array.from({ length: k }, (_, j) => modPow(g, j, p));
      table = new Uint8Array(n * n);
      for (let x = 0; x < n; x++) {
        const xi = Math.floor(x / p), xb = x % p, xa = powers[xi];
        for (let y = 0; y < n; y++) {
          const yi = Math.floor(y / p), yb = y % p;
          table[x * n + y] = p * ((xi + yi) % k) + ((xa * yb + xb) % p);
        }
      }
    } else if (taskName === "f110") {
      n = 110;
      table = new Uint8Array(n * n);
      for (let x = 0; x < n; x++) {
        const xa = Math.floor(x / 11) + 1, xb = x % 11;
        for (let y = 0; y < n; y++) {
          const ya = Math.floor(y / 11) + 1, yb = y % 11;
          const sc = (xa * ya) % 11;
          const sh = (xa * yb + xb) % 11;
          table[x * n + y] = 11 * (sc - 1) + sh;
        }
      }
    } else if (taskName === "s5") {
      // Generate all 120 permutations of [0,1,2,3,4] in lexicographic order
      const perms = [];
      function permute(arr, m = []) {
        if (arr.length === 0) { perms.push(m); return; }
        for (let i = 0; i < arr.length; i++) {
          const next = arr.slice();
          const cur = next.splice(i, 1);
          permute(next, m.concat(cur));
        }
      }
      permute([0, 1, 2, 3, 4]);
      const idxMap = new Map(perms.map((p, i) => [p.join(""), i]));
      n = 120;
      table = new Uint8Array(n * n);
      for (let a = 0; a < n; a++) {
        const pa = perms[a];
        for (let b = 0; b < n; b++) {
          const pb = perms[b];
          const comp = [pa[pb[0]], pa[pb[1]], pa[pb[2]], pa[pb[3]], pa[pb[4]]].join("");
          table[a * n + b] = idxMap.get(comp);
        }
      }
    }

    const res = n > 0 ? { n, table } : null;
    cayleyCache[taskName] = res;
    return res;
  }

  function paletteRGB(u) {
    // Deep indigo -> electric cyan -> amber perceptual colormap
    if (u < 0.5) {
      const k = u * 2;
      return [
        Math.round(18 + k * (34 - 18)),
        Math.round(24 + k * (211 - 24)),
        Math.round(68 + k * (238 - 68)),
      ];
    } else {
      const k = (u - 0.5) * 2;
      return [
        Math.round(34 + k * (245 - 34)),
        Math.round(211 + k * (158 - 211)),
        Math.round(238 + k * (11 - 238)),
      ];
    }
  }

  Visuals.renderCayleyTable = function (canvas, readoutEl, taskName) {
    if (!canvas) return;
    const data = buildCayley(taskName);
    const ctx = canvas.getContext("2d");
    if (!data) {
      canvas.width = 210;
      canvas.height = 210;
      ctx.fillStyle = "#0b101d";
      ctx.fillRect(0, 0, 210, 210);
      ctx.fillStyle = "#7c8ea8";
      ctx.font = '12px "JetBrains Mono", monospace';
      ctx.textAlign = "center";
      ctx.fillText("Custom Group", 105, 105);
      return;
    }
    const { n, table } = data;
    canvas.width = n;
    canvas.height = n;
    const img = ctx.createImageData(n, n);
    for (let i = 0; i < n * n; i++) {
      const [r, g, b] = paletteRGB(table[i] / Math.max(1, n - 1));
      img.data[i * 4] = r;
      img.data[i * 4 + 1] = g;
      img.data[i * 4 + 2] = b;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);

    canvas.onmousemove = (e) => {
      const rect = canvas.getBoundingClientRect();
      const col = Math.min(n - 1, Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * n)));
      const row = Math.min(n - 1, Math.max(0, Math.floor(((e.clientY - rect.top) / rect.height) * n)));
      const prod = table[row * n + col];
      const comm = table[col * n + row];
      if (readoutEl) {
        readoutEl.textContent = `(${row} · ${col}) = ${prod}` + (prod !== comm ? `  ≠  (${col} · ${row}) = ${comm}` : "  (commutes)");
      }
    };
    canvas.onmouseleave = () => {
      if (readoutEl) readoutEl.textContent = `Hover Cayley table (${n}×${n})`;
    };
    if (readoutEl) readoutEl.textContent = `Hover Cayley table (${n}×${n})`;
  };

  global.GDNN_VISUALS = Visuals;
})(window);
