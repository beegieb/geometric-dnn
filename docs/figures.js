(() => {
  "use strict";

  const C = {
    sta: "#c84b31",
    diag: "#0d7c7e",
    std: "#5c6678",
    scr: "#8b5cf6",
    copy: "#1d6fd8",
    gold: "#c27d18",
    grid: "#e8e4da",
    axis: "#9aa2b1",
    ink: "#1a1d24",
    muted: "#6c7585",
  };

  function el(tag, attrs = {}, text = null) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    if (text !== null) node.textContent = text;
    return node;
  }

  function clear(id) {
    const host = document.getElementById(id);
    if (!host) return null;
    host.innerHTML = "";
    return host;
  }

  /* =========================================================================
   * FIGURE 1: Experiment 1b — 8-Group Irrep Phase Transition (d_max >= 3)
   * ========================================================================= */
  function renderFig1() {
    const host = clear("fig-irrep");
    if (!host) return;

    const groups = [
      { id: "modadd", label: "Z113", d: "d=1" },
      { id: "z11xz11", label: "Z11²", d: "d=1" },
      { id: "d60", label: "D60", d: "d=2" },
      { id: "z37k3", label: "Z37⋊Z3", d: "d=3" },
      { id: "z29k4", label: "Z29⋊Z4", d: "d=4" },
      { id: "z19k6", label: "Z19⋊Z6", d: "d=6" },
      { id: "s5", label: "S5", d: "d=6" },
      { id: "f110", label: "F110", d: "d=10" },
    ];
    // Values > max tested fraction (0.40 on S5 for relu, 0.50 elsewhere) plotted with ×
    const series = [
      { name: "gsquare Cl(8,0)", color: C.sta, vals: [0.20, 0.40, 0.25, 0.25, 0.25, 0.25, 0.175, 0.25] },
      { name: "scrambled (non-assoc)", color: C.scr, vals: [0.20, 0.20, 0.25, 0.35, 0.30, 0.35, 0.30, 0.40] },
      { name: "square (1D diag)", color: C.diag, vals: [0.125, 0.175, 0.20, null, 0.30, 0.50, 0.35, null] },
      { name: "relu", color: C.std, vals: [0.25, 0.25, 0.20, null, null, null, "gt04", null] },
    ];

    const W = 760, H = 320;
    const m = { l: 58, r: 22, t: 48, b: 54 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "8-group sample-efficiency frontier" });

    const xOf = (i) => m.l + (i + 0.5) * (pw / groups.length);
    const yOf = (v) => m.t + ph * (1 - (v - 0.08) / (0.62 - 0.08));

    // Shaded d_max >= 3 region
    const splitX = (xOf(2) + xOf(3)) / 2;
    svg.appendChild(el("rect", {
      x: splitX, y: m.t, width: m.l + pw - splitX, height: ph,
      fill: "#fdf2ef", opacity: 0.72,
    }));
    svg.appendChild(el("line", {
      x1: splitX, x2: splitX, y1: m.t, y2: m.t + ph,
      stroke: C.sta, "stroke-dasharray": "4,4", "stroke-width": 1.3, opacity: 0.7,
    }));
    svg.appendChild(el("text", {
      x: splitX + 8, y: m.t - 8, fill: C.sta, "font-size": 10.2, "font-weight": 700, "font-family": "Inter, sans-serif",
    }, "Higher-Irrep Regime (d_max ≥ 3): ReLU fails 5/5"));
    svg.appendChild(el("text", {
      x: m.l + 8, y: m.t - 8, fill: C.muted, "font-size": 10.2, "font-weight": 600, "font-family": "Inter, sans-serif",
    }, "d_max ≤ 2"));

    // Grid & Y ticks
    [0.15, 0.25, 0.35, 0.45, 0.55].forEach((tick) => {
      const y = yOf(tick);
      svg.appendChild(el("line", { x1: m.l, x2: m.l + pw, y1: y, y2: y, stroke: C.grid, "stroke-width": 1 }));
      svg.appendChild(el("text", {
        x: m.l - 8, y: y + 3.5, "text-anchor": "end", fill: C.muted,
        "font-size": 10, "font-family": "JetBrains Mono, monospace",
      }, tick > 0.50 ? ">0.50" : tick.toFixed(2)));
    });
    svg.appendChild(el("text", {
      x: 15, y: m.t + ph / 2, transform: `rotate(-90 15 ${m.t + ph / 2})`,
      "text-anchor": "middle", fill: C.muted, "font-size": 10.5, "font-weight": 600, "font-family": "Inter, sans-serif",
    }, "Min Training Fraction (lower is better)"));

    // X labels
    groups.forEach((g, i) => {
      const x = xOf(i);
      svg.appendChild(el("text", {
        x, y: m.t + ph + 18, "text-anchor": "middle", fill: C.ink,
        "font-size": 11, "font-weight": 700, "font-family": "Inter, sans-serif",
      }, g.label));
      svg.appendChild(el("text", {
        x, y: m.t + ph + 33, "text-anchor": "middle", fill: C.muted,
        "font-size": 9.8, "font-family": "JetBrains Mono, monospace",
      }, g.d));
    });

    // Plot series with small horizontal offsets to avoid dot overlap
    const jitter = [-6, -2, 2, 6];
    series.forEach((s, si) => {
      let pathD = "";
      s.vals.forEach((v, i) => {
        if (typeof v !== "number") return;
        const x = xOf(i) + jitter[si];
        const y = yOf(v);
        pathD += (pathD && typeof s.vals[i - 1] === "number" ? " L " : " M ") + `${x.toFixed(1)} ${y.toFixed(1)}`;
      });
      if (pathD) {
        svg.appendChild(el("path", {
          d: pathD, fill: "none", stroke: s.color, "stroke-width": si === 0 ? 2.5 : 1.8,
          opacity: si === 0 ? 1 : 0.85,
        }));
      }
      s.vals.forEach((v, i) => {
        const x = xOf(i) + jitter[si];
        if (v === "gt04") {
          const y = yOf(0.44);
          svg.appendChild(el("text", {
            x, y: y + 4, "text-anchor": "middle", fill: s.color,
            "font-size": 11, "font-weight": 700, "font-family": "Inter, sans-serif",
          }, "×"));
          svg.appendChild(el("text", {
            x, y: y - 5, "text-anchor": "middle", fill: C.muted,
            "font-size": 8.2, "font-family": "JetBrains Mono, monospace",
          }, ">0.4"));
        } else if (v === null) {
          const y = yOf(0.555) + (si === 2 ? -4 : 4);
          svg.appendChild(el("text", {
            x, y: y + 4, "text-anchor": "middle", fill: s.color,
            "font-size": 11, "font-weight": 700, "font-family": "Inter, sans-serif",
          }, "×"));
        } else {
          const y = yOf(v);
          svg.appendChild(el("circle", {
            cx: x, cy: y, r: si === 0 ? 4.8 : 3.8, fill: s.color, stroke: "#fff", "stroke-width": 1.3,
          }));
        }
      });
    });

    // Legend
    let lx = m.l;
    series.forEach((s) => {
      svg.appendChild(el("circle", { cx: lx + 5, cy: 16, r: 4.5, fill: s.color }));
      svg.appendChild(el("text", {
        x: lx + 14, y: 20, fill: C.ink, "font-size": 10.5, "font-weight": 600, "font-family": "Inter, sans-serif",
      }, s.name));
      lx += s.name.length * 6.8 + 26;
    });
    svg.appendChild(el("text", {
      x: m.l + pw, y: 20, "text-anchor": "end", fill: C.muted,
      "font-size": 9.5, "font-family": "Inter, sans-serif",
    }, "× = failed at max tested fraction"));

    host.appendChild(svg);
  }

  /* =========================================================================
   * FIGURE 2: Phase 3A Spacetime Signatures (left) + Phase 4C TinyStories (right)
   * ========================================================================= */
  function renderFig2() {
    const host = clear("fig-spacetime-attn");
    if (!host) return;

    const W = 760, H = 290;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Phase 3A spacetime signatures and Phase 4C TinyStories perplexity" });

    // Panel A (Left): Phase 3A s5_seq Test Final Accuracy
    const p3 = [
      { label: "Cl(3,1) M4(R)", val: 0.967, err: 0.037, color: C.sta },
      { label: "Cl(1,3) M2(H)", val: 0.934, err: 0.021, color: "#df6c53" },
      { label: "Cl(2,2) M4(R)", val: 0.933, err: 0.031, color: "#e58972" },
      { label: "Cl(3,0) M2(C)", val: 0.878, err: 0.100, color: C.gold },
      { label: "Cl(4,0) Eucl.", val: 0.837, err: 0.096, color: C.std },
      { label: "SwiGLU (1D)", val: 0.820, err: 0.074, color: C.diag },
      { label: "Scrambled 16D", val: 0.711, err: 0.126, color: C.scr },
    ];

    svg.appendChild(el("text", {
      x: 16, y: 20, fill: C.ink, "font-size": 11.5, "font-weight": 700, "font-family": "Inter, sans-serif",
    }, "A. s5_seq Accuracy by 4D Signature (N=2500)"));

    const lX = 110, lW = 212, rowH = 31, startY = 38;
    const scaleA = (v) => lX + ((v - 0.50) / 0.54) * lW;

    [0.6, 0.7, 0.8, 0.9, 1.0].forEach((t) => {
      const x = scaleA(t);
      svg.appendChild(el("line", { x1: x, x2: x, y1: startY - 4, y2: startY + p3.length * rowH - 6, stroke: C.grid }));
      svg.appendChild(el("text", {
        x, y: startY + p3.length * rowH + 10, "text-anchor": "middle", fill: C.muted,
        "font-size": 9.5, "font-family": "JetBrains Mono, monospace",
      }, `${Math.round(t * 100)}%`));
    });

    p3.forEach((d, i) => {
      const y = startY + i * rowH;
      const bw = Math.max(2, scaleA(d.val) - lX);
      svg.appendChild(el("text", {
        x: lX - 8, y: y + 14, "text-anchor": "end", fill: i === 0 ? C.sta : C.ink,
        "font-size": 10.2, "font-weight": i === 0 ? 700 : 500, "font-family": "Inter, sans-serif",
      }, d.label));
      svg.appendChild(el("rect", {
        x: lX, y: y + 2, width: bw, height: 17, rx: 4, fill: d.color, opacity: i === 0 ? 0.95 : 0.82,
      }));
      // Error whisker
      const ex1 = scaleA(Math.max(0.51, d.val - d.err));
      const ex2 = scaleA(Math.min(1.01, d.val + d.err));
      svg.appendChild(el("line", { x1: ex1, x2: ex2, y1: y + 10.5, y2: y + 10.5, stroke: C.ink, "stroke-width": 1.3 }));
      svg.appendChild(el("text", {
        x: ex2 + 6, y: y + 14, fill: C.ink,
        "font-size": 9.4, "font-weight": 700, "font-family": "JetBrains Mono, monospace",
      }, `${(d.val * 100).toFixed(1)}%`));
    });

    // Divider
    svg.appendChild(el("line", { x1: 386, x2: 386, y1: 12, y2: H - 14, stroke: C.grid, "stroke-width": 1.2 }));

    // Panel B (Right): Phase 4C TinyStories 3.1M Val PPL (lower is better)
    const p4c = [
      { label: "geo-gate Cl(3,1)", val: 6.33, err: 0.01, color: C.sta },
      { label: "geo-gate Cl(3,0)", val: 6.35, err: 0.02, color: "#df6c53" },
      { label: "diag-res-gate", val: 6.35, err: 0.04, color: C.diag },
      { label: "Full Cl(3,1) (0-act)", val: 6.37, err: 0.01, color: C.gold },
      { label: "scrambled Cl(4,0)", val: 6.38, err: 0.04, color: C.scr },
      { label: "scrambled Cl(3,0)", val: 6.40, err: 0.00, color: "#a78bfa" },
      { label: "std + SwiGLU", val: 6.41, err: 0.03, color: C.std },
    ];

    svg.appendChild(el("text", {
      x: 404, y: 20, fill: C.ink, "font-size": 11.5, "font-weight": 700, "font-family": "Inter, sans-serif",
    }, "B. TinyStories 3.1M Val PPL (2 seeds, lower better)"));

    const rX = 526, rW = 190;
    const scaleB = (v) => rX + ((v - 6.28) / (6.46 - 6.28)) * rW;

    [6.30, 6.35, 6.40, 6.45].forEach((t) => {
      const x = scaleB(t);
      svg.appendChild(el("line", { x1: x, x2: x, y1: startY - 4, y2: startY + p4c.length * rowH - 6, stroke: C.grid }));
      svg.appendChild(el("text", {
        x, y: startY + p4c.length * rowH + 10, "text-anchor": "middle", fill: C.muted,
        "font-size": 9.5, "font-family": "JetBrains Mono, monospace",
      }, t.toFixed(2)));
    });

    p4c.forEach((d, i) => {
      const y = startY + i * rowH;
      const cx = scaleB(d.val);
      svg.appendChild(el("text", {
        x: rX - 8, y: y + 14, "text-anchor": "end", fill: i === 0 ? C.sta : C.ink,
        "font-size": 10.2, "font-weight": i === 0 ? 700 : 500, "font-family": "Inter, sans-serif",
      }, d.label));
      svg.appendChild(el("line", {
        x1: rX, x2: cx, y1: y + 10.5, y2: y + 10.5, stroke: d.color, "stroke-width": 4, opacity: 0.35,
      }));
      if (d.err > 0) {
        svg.appendChild(el("line", {
          x1: scaleB(d.val - d.err), x2: scaleB(d.val + d.err),
          y1: y + 10.5, y2: y + 10.5, stroke: d.color, "stroke-width": 2,
        }));
      }
      svg.appendChild(el("circle", { cx, cy: y + 10.5, r: i === 0 ? 5.5 : 4.5, fill: d.color, stroke: "#fff", "stroke-width": 1.4 }));
      svg.appendChild(el("text", {
        x: scaleB(d.val + d.err) + 7, y: y + 14, fill: i === 0 ? C.sta : C.ink,
        "font-size": 9.8, "font-weight": 700, "font-family": "JetBrains Mono, monospace",
      }, d.val.toFixed(2)));
    });

    host.appendChild(svg);
  }

  /* =========================================================================
   * FIGURE 3: Query-Basis Interference & Disjoint Head-Split Recovery
   * ========================================================================= */
  function renderFig3() {
    const host = clear("fig-interference");
    if (!host) return;

    const W = 760, H = 295;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Shared-Q geometric interference and disjoint head-split recovery" });

    // Panel A: L0 -> L7 Query G0 Identity Concentration (Prose domain)
    svg.appendChild(el("text", {
      x: 16, y: 20, fill: C.ink, "font-size": 11.5, "font-weight": 700, "font-family": "Inter, sans-serif",
    }, "A. Shared-Q vs. Disjoint Head-Split (Prose G0)"));

    const m = { l: 48, t: 40, w: 345, h: 192 };
    const xL = (l) => m.l + (l / 7) * m.w;
    const yG = (v) => m.t + m.h * (1 - v / 0.74);

    [0.0, 0.2, 0.4, 0.6].forEach((t) => {
      const y = yG(t);
      svg.appendChild(el("line", { x1: m.l, x2: m.l + m.w, y1: y, y2: y, stroke: C.grid }));
      svg.appendChild(el("text", {
        x: m.l - 7, y: y + 3.5, "text-anchor": "end", fill: C.muted,
        "font-size": 9.5, "font-family": "JetBrains Mono, monospace",
      }, `${Math.round(t * 100)}%`));
    });
    // Random baseline 6.25%
    svg.appendChild(el("line", {
      x1: m.l, x2: m.l + m.w, y1: yG(0.0625), y2: yG(0.0625),
      stroke: C.axis, "stroke-dasharray": "3,3",
    }));
    for (let l = 0; l < 8; l++) {
      svg.appendChild(el("text", {
        x: xL(l), y: m.t + m.h + 16, "text-anchor": "middle", fill: C.muted,
        "font-size": 9.8, "font-family": "JetBrains Mono, monospace",
      }, `L${l}`));
    }

    const curves = [
      { name: "headsplit H4–7 Cl(3,1)", color: C.sta, dash: "", vals: [0.55, 0.69, 0.59, 0.48, 0.18, 0.28, 0.32, 0.18] },
      { name: "sta-tok (standalone)", color: C.gold, dash: "5,3", vals: [0.54, 0.61, 0.55, 0.37, 0.32, 0.25, 0.22, 0.20] },
      { name: "hybrid-tok (shared Q)", color: C.scr, dash: "", vals: [0.36, 0.32, 0.29, 0.22, 0.15, 0.11, 0.14, 0.12] },
      { name: "headsplit H0–3 Diag", color: C.diag, dash: "", vals: [0.07, 0.06, 0.06, 0.08, 0.07, 0.07, 0.08, 0.07] },
    ];
    curves.forEach((c) => {
      const d = c.vals.map((v, i) => `${i === 0 ? "M" : "L"} ${xL(i).toFixed(1)} ${yG(v).toFixed(1)}`).join(" ");
      svg.appendChild(el("path", {
        d, fill: "none", stroke: c.color, "stroke-width": 2.3,
        "stroke-dasharray": c.dash || "none",
      }));
      c.vals.forEach((v, i) => {
        svg.appendChild(el("circle", { cx: xL(i), cy: yG(v), r: 3.1, fill: c.color }));
      });
    });

    // Legend under Panel A
    curves.forEach((c, idx) => {
      const lx = 18 + (idx % 2) * 195;
      const ly = 266 + Math.floor(idx / 2) * 16;
      svg.appendChild(el("line", { x1: lx, x2: lx + 14, y1: ly - 3, y2: ly - 3, stroke: c.color, "stroke-width": 2.5, "stroke-dasharray": c.dash || "none" }));
      svg.appendChild(el("text", { x: lx + 19, y: ly, fill: C.ink, "font-size": 9.8, "font-weight": 600, "font-family": "Inter, sans-serif" }, c.name));
    });

    // Panel B: 50M Code+Math+Prose 8-Arm Mix Validation Loss
    svg.appendChild(el("line", { x1: 416, x2: 416, y1: 12, y2: H - 14, stroke: C.grid, "stroke-width": 1.2 }));
    svg.appendChild(el("text", {
      x: 432, y: 20, fill: C.ink, "font-size": 11.5, "font-weight": 700, "font-family": "Inter, sans-serif",
    }, "B. 50M Code+Math+Prose Mix Loss (8 Arms)"));

    const arms = [
      { label: "diag-tok", val: 2.4890, color: C.diag },
      { label: "diag", val: 2.4927, color: "#3aa3a5" },
      { label: "headsplit-tok", val: 2.4953, color: C.gold },
      { label: "sta-tok", val: 2.4996, color: C.sta },
      { label: "sta", val: 2.5008, color: "#df6c53" },
      { label: "std (baseline)", val: 2.5104, color: C.std },
      { label: "hybrid (shared Q)", val: 2.5125, color: C.scr },
      { label: "hybrid-tok (shared)", val: 2.5136, color: "#a78bfa" },
    ];
    const bX = 548, bW = 160, rH = 27.5, bY = 38;
    const xLoss = (v) => bX + ((v - 2.484) / (2.518 - 2.484)) * bW;

    [2.49, 2.50, 2.51].forEach((t) => {
      const x = xLoss(t);
      svg.appendChild(el("line", { x1: x, x2: x, y1: bY - 4, y2: bY + arms.length * rH - 4, stroke: C.grid }));
      svg.appendChild(el("text", {
        x, y: bY + arms.length * rH + 10, "text-anchor": "middle", fill: C.muted,
        "font-size": 9.4, "font-family": "JetBrains Mono, monospace",
      }, t.toFixed(2)));
    });

    arms.forEach((a, i) => {
      const y = bY + i * rH;
      const x = xLoss(a.val);
      svg.appendChild(el("text", {
        x: bX - 8, y: y + 13, "text-anchor": "end", fill: i === 2 ? C.gold : C.ink,
        "font-size": 10, "font-weight": (i === 0 || i === 2 || i === 3) ? 700 : 500, "font-family": "Inter, sans-serif",
      }, a.label));
      svg.appendChild(el("rect", {
        x: bX, y: y + 2.5, width: Math.max(4, x - bX), height: 15, rx: 3.5, fill: a.color, opacity: 0.88,
      }));
      svg.appendChild(el("text", {
        x: x + 6, y: y + 13.5, fill: C.ink,
        "font-size": 9.4, "font-weight": 700, "font-family": "JetBrains Mono, monospace",
      }, a.val.toFixed(4)));
    });

    host.appendChild(svg);
  }

  /* =========================================================================
   * FIGURE 4: Phase 6 — 124M × 2.5B Learning Curves + 50M -> 124M Gap Shrinkage
   * ========================================================================= */
  function renderFig4() {
    const host = clear("fig-scale124m");
    if (!host) return;

    const W = 760, H = 295;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "124M 2.5B token learning curves and 50M to 124M gap shrinkage" });

    // Panel A: 124M Validation Loss Curve (419M -> 2500M zoomed for clarity)
    const toks = [419, 734, 1049, 1468, 1783, 2097, 2500];
    const curves = [
      { name: "std-swiglu (2.0863)", color: C.std, vals: [2.4735, 2.3704, 2.3030, 2.2309, 2.1831, 2.1054, 2.0863] },
      { name: "sta-tok-swiglu (2.0764)", color: C.sta, vals: [2.4635, 2.3519, 2.2794, 2.2047, 2.1598, 2.0960, 2.0764] },
      { name: "diag-tok-swiglu (2.0725)", color: C.diag, vals: [2.4535, 2.3498, 2.2756, 2.2022, 2.1593, 2.0917, 2.0725] },
    ];

    svg.appendChild(el("text", {
      x: 16, y: 20, fill: C.ink, "font-size": 11.5, "font-weight": 700, "font-family": "Inter, sans-serif",
    }, "A. 124M GPT-2 Small Validation Loss (0.4B → 2.5B Tokens)"));

    const m = { l: 54, t: 38, w: 395, h: 202 };
    const xT = (t) => m.l + ((t - 380) / (2560 - 380)) * m.w;
    const yL = (v) => m.t + m.h * (1 - (v - 2.04) / (2.50 - 2.04));

    [2.05, 2.15, 2.25, 2.35, 2.45].forEach((t) => {
      const y = yL(t);
      svg.appendChild(el("line", { x1: m.l, x2: m.l + m.w, y1: y, y2: y, stroke: C.grid }));
      svg.appendChild(el("text", {
        x: m.l - 8, y: y + 3.5, "text-anchor": "end", fill: C.muted,
        "font-size": 9.5, "font-family": "JetBrains Mono, monospace",
      }, t.toFixed(2)));
    });
    [500, 1000, 1500, 2000, 2500].forEach((t) => {
      const x = xT(t);
      svg.appendChild(el("line", { x1: x, x2: x, y1: m.t, y2: m.t + m.h, stroke: C.grid, opacity: 0.6 }));
      svg.appendChild(el("text", {
        x, y: m.t + m.h + 16, "text-anchor": "middle", fill: C.muted,
        "font-size": 9.5, "font-family": "JetBrains Mono, monospace",
      }, `${(t / 1000).toFixed(1)}B`));
    });
    svg.appendChild(el("text", {
      x: m.l + m.w / 2, y: m.t + m.h + 33, "text-anchor": "middle", fill: C.muted,
      "font-size": 10, "font-weight": 600, "font-family": "Inter, sans-serif",
    }, "Training Tokens Seen"));

    curves.forEach((c) => {
      const d = c.vals.map((v, i) => `${i === 0 ? "M" : "L"} ${xT(toks[i]).toFixed(1)} ${yL(v).toFixed(1)}`).join(" ");
      svg.appendChild(el("path", { d, fill: "none", stroke: c.color, "stroke-width": 2.4 }));
      c.vals.forEach((v, i) => {
        svg.appendChild(el("circle", { cx: xT(toks[i]), cy: yL(v), r: 3.2, fill: c.color, stroke: "#fff", "stroke-width": 1 }));
      });
    });

    // Legend box top-right of Panel A
    curves.forEach((c, i) => {
      const ly = m.t + 16 + i * 18;
      svg.appendChild(el("line", { x1: m.l + 210, x2: m.l + 226, y1: ly - 3, y2: ly - 3, stroke: c.color, "stroke-width": 2.5 }));
      svg.appendChild(el("text", { x: m.l + 232, y: ly, fill: C.ink, "font-size": 10, "font-weight": 600, "font-family": "Inter, sans-serif" }, c.name));
    });

    // Panel B: 50M -> 124M Gap Shrinkage (sta-tok minus diag-tok, in milli-nats)
    svg.appendChild(el("line", { x1: 472, x2: 472, y1: 12, y2: H - 14, stroke: C.grid, "stroke-width": 1.2 }));
    svg.appendChild(el("text", {
      x: 488, y: 20, fill: C.ink, "font-size": 11.5, "font-weight": 700, "font-family": "Inter, sans-serif",
    }, "B. sta-tok vs. diag-tok Gap Shrinkage"));

    const domains = [
      { label: "Overall Mix", g50: 10.6, g124: 3.9, ratio: "2.7×" },
      { label: "Python Code", g50: 11.5, g124: 1.8, ratio: "6.4×" },
      { label: "FineMath-4+", g50: 11.1, g124: 4.6, ratio: "2.4×" },
      { label: "FineWeb Prose", g50: 8.9, g124: 5.9, ratio: "1.5×" },
    ];
    const pX = 502, pW = 228, y0 = 56, stepY = 54;
    const xG = (v) => pX + (v / 14.5) * pW;

    domains.forEach((d, i) => {
      const y = y0 + i * stepY;
      svg.appendChild(el("text", {
        x: pX, y: y - 6, fill: C.ink, "font-size": 10.5, "font-weight": 700, "font-family": "Inter, sans-serif",
      }, d.label));
      svg.appendChild(el("text", {
        x: pX + pW, y: y - 6, "text-anchor": "end", fill: C.sta, "font-size": 10.5, "font-weight": 700, "font-family": "JetBrains Mono, monospace",
      }, `${d.ratio} tighter`));

      // 50M bar
      svg.appendChild(el("rect", { x: pX, y: y, width: xG(d.g50) - pX, height: 11, rx: 3, fill: "#d5cfc2" }));
      svg.appendChild(el("text", {
        x: xG(d.g50) + 5, y: y + 9.5, fill: C.muted, "font-size": 9, "font-family": "JetBrains Mono, monospace",
      }, `50M: +${d.g50.toFixed(1)}m`));

      // 124M bar
      svg.appendChild(el("rect", { x: pX, y: y + 14, width: Math.max(4, xG(d.g124) - pX), height: 11, rx: 3, fill: C.sta }));
      svg.appendChild(el("text", {
        x: xG(d.g124) + 5, y: y + 23.5, fill: C.sta, "font-size": 9.2, "font-weight": 700, "font-family": "JetBrains Mono, monospace",
      }, `124M: +${d.g124.toFixed(1)}m`));
    });
    svg.appendChild(el("text", {
      x: 488, y: H - 10, fill: C.muted, "font-size": 9.1, "font-family": "Inter, sans-serif",
    }, "Milli-nats (×10⁻³ loss); lower = closer to diag-tok."));

    host.appendChild(svg);
  }

  /* =========================================================================
   * FIGURE 5: Phase 6 — 3-Stage 12-Layer Spacetime Circuit (interactive domain)
   * ========================================================================= */
  const CIRCUIT_DATA = {
    math: {
      g0: [0.816, 0.666, 0.488, 0.437, 0.324, 0.266, 0.377, 0.239, 0.235, 0.249, 0.250, 0.190],
      gate: [0.4959, 0.5272, 0.5255, 0.5096, 0.4933, 0.4436, 0.4526, 0.4232, 0.5229, 0.6087, 0.6423, 0.6552],
      peak: "81.6% (13.1× random)",
    },
    code: {
      g0: [0.65, 0.66, 0.47, 0.46, 0.32, 0.23, 0.34, 0.24, 0.21, 0.24, 0.22, 0.18],
      gate: [0.5041, 0.5122, 0.5162, 0.5203, 0.5319, 0.4510, 0.4470, 0.4530, 0.5267, 0.6042, 0.5674, 0.6183],
      peak: "66.0% (10.6× random)",
    },
    prose: {
      g0: [0.80, 0.66, 0.61, 0.56, 0.36, 0.37, 0.48, 0.30, 0.27, 0.30, 0.25, 0.15],
      gate: [0.4954, 0.5394, 0.5312, 0.5313, 0.5148, 0.4793, 0.5045, 0.4541, 0.4716, 0.5834, 0.5961, 0.6312],
      peak: "80.0% (12.8× random)",
    },
  };

  function renderFig5(domain = "math") {
    const host = clear("fig-circuit");
    if (!host) return;
    const data = CIRCUIT_DATA[domain] || CIRCUIT_DATA.math;

    const W = 760, H = 310;
    const m = { l: 56, r: 58, t: 44, b: 44 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Three-stage 12-layer spacetime circuit" });

    const xOf = (i) => m.l + (i / 11) * pw;
    const yG0 = (v) => m.t + ph * (1 - v / 0.90);
    const yGate = (v) => m.t + ph * (1 - (v - 0.35) / (0.70 - 0.35));

    // Stage background bands: L0-L4, L5-L7, L8-L11
    const s1End = (xOf(4) + xOf(5)) / 2;
    const s2End = (xOf(7) + xOf(8)) / 2;
    svg.appendChild(el("rect", { x: m.l, y: m.t, width: s1End - m.l, height: ph, fill: "#fdf2ef", opacity: 0.85 }));
    svg.appendChild(el("rect", { x: s1End, y: m.t, width: s2End - s1End, height: ph, fill: "#edf4fd", opacity: 0.9 }));
    svg.appendChild(el("rect", { x: s2End, y: m.t, width: m.l + pw - s2End, height: ph, fill: "#f6f0fd", opacity: 0.85 }));

    const stageLabels = [
      { x: (m.l + s1End) / 2, t: "Early (L0–L4): Scalar Identity", c: C.sta },
      { x: (s1End + s2End) / 2, t: "Mid (L5–L7): Copy", c: C.copy },
      { x: (s2End + m.l + pw) / 2, t: "Late (L8–L11): Composition", c: C.scr },
    ];
    stageLabels.forEach((s) => {
      svg.appendChild(el("text", {
        x: s.x, y: m.t - 10, "text-anchor": "middle", fill: s.c,
        "font-size": 10.2, "font-weight": 700, "font-family": "Inter, sans-serif",
      }, s.t));
    });

    // Horizontal gridlines (left axis: G0)
    [0.0, 0.2, 0.4, 0.6, 0.8].forEach((t) => {
      const y = yG0(t);
      svg.appendChild(el("line", { x1: m.l, x2: m.l + pw, y1: y, y2: y, stroke: C.grid }));
      svg.appendChild(el("text", {
        x: m.l - 8, y: y + 3.5, "text-anchor": "end", fill: C.sta,
        "font-size": 9.8, "font-family": "JetBrains Mono, monospace",
      }, `${Math.round(t * 100)}%`));
    });
    // Right axis ticks: gate g(x_t)
    [0.40, 0.50, 0.60, 0.70].forEach((t) => {
      const y = yGate(t);
      svg.appendChild(el("text", {
        x: m.l + pw + 8, y: y + 3.5, "text-anchor": "start", fill: C.copy,
        "font-size": 9.8, "font-family": "JetBrains Mono, monospace",
      }, t.toFixed(2)));
    });

    // Axis titles
    svg.appendChild(el("text", {
      x: 15, y: m.t + ph / 2, transform: `rotate(-90 15 ${m.t + ph / 2})`,
      "text-anchor": "middle", fill: C.sta, "font-size": 10.2, "font-weight": 700, "font-family": "Inter, sans-serif",
    }, "Query G0 Scalar Identity"));
    svg.appendChild(el("text", {
      x: W - 13, y: m.t + ph / 2, transform: `rotate(90 ${W - 13} ${m.t + ph / 2})`,
      "text-anchor": "middle", fill: C.copy, "font-size": 10.2, "font-weight": 700, "font-family": "Inter, sans-serif",
    }, "Dynamic Gate g(x_t)"));

    // Reference lines: G0 random = 6.25%, g = 0.50
    svg.appendChild(el("line", {
      x1: m.l, x2: m.l + pw, y1: yG0(0.0625), y2: yG0(0.0625),
      stroke: C.sta, "stroke-dasharray": "3,3", opacity: 0.55,
    }));
    svg.appendChild(el("text", {
      x: m.l + pw - 4, y: yG0(0.0625) - 5, "text-anchor": "end", fill: C.sta,
      "font-size": 9, "font-family": "JetBrains Mono, monospace",
    }, "std / diag G0 ≈ 6.25% (random)"));

    svg.appendChild(el("line", {
      x1: m.l, x2: m.l + pw, y1: yGate(0.50), y2: yGate(0.50),
      stroke: C.copy, "stroke-dasharray": "3,3", opacity: 0.5,
    }));

    // X layer ticks
    for (let i = 0; i < 12; i++) {
      svg.appendChild(el("text", {
        x: xOf(i), y: m.t + ph + 18, "text-anchor": "middle", fill: C.ink,
        "font-size": 10, "font-weight": 600, "font-family": "JetBrains Mono, monospace",
      }, `L${i}`));
    }

    // Plot G0 curve
    const dG0 = data.g0.map((v, i) => `${i === 0 ? "M" : "L"} ${xOf(i).toFixed(1)} ${yG0(v).toFixed(1)}`).join(" ");
    svg.appendChild(el("path", { d: dG0, fill: "none", stroke: C.sta, "stroke-width": 2.7 }));
    data.g0.forEach((v, i) => {
      svg.appendChild(el("circle", { cx: xOf(i), cy: yG0(v), r: 4.2, fill: C.sta, stroke: "#fff", "stroke-width": 1.3 }));
    });

    // Plot g(x_t) curve
    const dGate = data.gate.map((v, i) => `${i === 0 ? "M" : "L"} ${xOf(i).toFixed(1)} ${yGate(v).toFixed(1)}`).join(" ");
    svg.appendChild(el("path", { d: dGate, fill: "none", stroke: C.copy, "stroke-width": 2.7 }));
    data.gate.forEach((v, i) => {
      svg.appendChild(el("rect", {
        x: xOf(i) - 3.6, y: yGate(v) - 3.6, width: 7.2, height: 7.2, rx: 1.5,
        fill: C.copy, stroke: "#fff", "stroke-width": 1.2,
      }));
    });

    // Callout annotations (positioned cleanly above peak point so it never crosses curve segments)
    const peakVal = Math.max(...data.g0);
    const peakIdx = data.g0.indexOf(peakVal);
    svg.appendChild(el("text", {
      x: Math.max(m.l + 4, xOf(peakIdx) + (peakIdx === 0 ? 10 : 0)),
      y: yG0(peakVal) - (peakIdx === 0 ? 0 : 12),
      "text-anchor": peakIdx === 0 ? "start" : "middle",
      fill: C.sta,
      "font-size": 9.8, "font-weight": 700, "font-family": "JetBrains Mono, monospace",
    }, data.peak));
    svg.appendChild(el("text", {
      x: xOf(11) - 10, y: yGate(data.gate[11]) - 8, "text-anchor": "end", fill: C.copy,
      "font-size": 10, "font-weight": 700, "font-family": "JetBrains Mono, monospace",
    }, `g = ${data.gate[11].toFixed(3)}`));

    // Legend
    svg.appendChild(el("circle", { cx: m.l + 6, cy: H - 10, r: 4, fill: C.sta }));
    svg.appendChild(el("text", { x: m.l + 15, y: H - 6.5, fill: C.ink, "font-size": 10, "font-weight": 600, "font-family": "Inter, sans-serif" }, "G0 Scalar Identity (left axis)"));
    svg.appendChild(el("rect", { x: m.l + 210, y: H - 14, width: 7.5, height: 7.5, rx: 1.5, fill: C.copy }));
    svg.appendChild(el("text", { x: m.l + 223, y: H - 6.5, fill: C.ink, "font-size": 10, "font-weight": 600, "font-family": "Inter, sans-serif" }, "Dynamic Gate g(x_t) (right axis; <0.5 Copy, >0.5 Compose)"));

    host.appendChild(svg);
  }

  /* =========================================================================
   * FIGURE 6: 124M Causal Gate Interventions on 98,304 Locked Val Tokens
   * ========================================================================= */
  const SURGERY_DATA = {
    sta: [
      { label: "Baseline (learned)", ind: 96.4, alg: 80, mixPpl: 7.21, tag: "ref" },
      { label: "Freeze g(x) → static", ind: 95.0, alg: 80, mixPpl: 7.70, tag: "dyn" },
      { label: "Top-8 Ind Heads (5.6%) g=1", ind: 0.1, alg: 87, mixPpl: 18.61, tag: "surg" },
      { label: "Late (L8–11) g=0", ind: 88.2, alg: 60, mixPpl: 11.57, tag: "s3" },
      { label: "Mid (L5–7) g=1", ind: 0.1, alg: 40, mixPpl: 215.14, tag: "s2" },
      { label: "Early (L0–4) g=0", ind: 0.0, alg: 60, mixPpl: 3878.93, tag: "s1" },
    ],
    diag: [
      { label: "Baseline (learned)", ind: 94.9, alg: 73, mixPpl: 7.18, tag: "ref" },
      { label: "Freeze g(x) → static", ind: 93.2, alg: 60, mixPpl: 7.72, tag: "dyn" },
      { label: "Top-8 Ind Heads (5.6%) g=1", ind: 0.1, alg: 93, mixPpl: 19.59, tag: "surg" },
      { label: "Late (L8–11) g=0", ind: 79.2, alg: 73, mixPpl: 16.07, tag: "s3" },
      { label: "Mid (L5–7) g=1", ind: 1.1, alg: 33, mixPpl: 84.40, tag: "s2" },
      { label: "Early (L0–4) g=0", ind: 0.0, alg: 60, mixPpl: 4720.59, tag: "s1" },
    ],
  };

  function renderFig6(arm = "sta") {
    const host = clear("fig-surgery");
    if (!host) return;
    const rows = SURGERY_DATA[arm] || SURGERY_DATA.sta;
    const accent = arm === "sta" ? C.sta : C.diag;

    const W = 760, H = 268;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Causal gate interventions on 124M models" });

    // Column headers
    const col1 = 198, col2 = 382, col3 = 566, barW = 135;
    svg.appendChild(el("text", { x: 14, y: 20, fill: C.muted, "font-size": 10, "font-weight": 700, "font-family": "Inter, sans-serif" }, "INTERVENTION"));
    svg.appendChild(el("text", { x: col1, y: 20, fill: C.copy, "font-size": 10, "font-weight": 700, "font-family": "Inter, sans-serif" }, "INDUCTION COPY (%)"));
    svg.appendChild(el("text", { x: col2, y: 20, fill: accent, "font-size": 10, "font-weight": 700, "font-family": "Inter, sans-serif" }, "MATH ALGEBRA (15)"));
    svg.appendChild(el("text", { x: col3, y: 20, fill: C.ink, "font-size": 10, "font-weight": 700, "font-family": "Inter, sans-serif" }, "VAL MIX PPL (LOG)"));

    const rowH = 38, startY = 34;
    rows.forEach((r, i) => {
      const y = startY + i * rowH;
      if (r.tag === "surg") {
        svg.appendChild(el("rect", { x: 6, y: y - 4, width: W - 12, height: rowH - 4, rx: 6, fill: "#fdf2ef", stroke: "#f0cfc7" }));
      }
      svg.appendChild(el("text", {
        x: 14, y: y + 17, fill: r.tag === "surg" ? C.sta : C.ink,
        "font-size": 10.6, "font-weight": (r.tag === "ref" || r.tag === "surg") ? 700 : 500, "font-family": "Inter, sans-serif",
      }, r.label));

      // Col 1: Induction Copy (0..100%)
      svg.appendChild(el("rect", { x: col1, y: y + 5, width: barW, height: 15, rx: 3.5, fill: "#eef1f6" }));
      if (r.ind > 0) {
        svg.appendChild(el("rect", { x: col1, y: y + 5, width: (r.ind / 100) * barW, height: 15, rx: 3.5, fill: C.copy, opacity: 0.88 }));
      }
      svg.appendChild(el("text", {
        x: col1 + barW + 6, y: y + 16, fill: r.ind <= 1.5 ? "#a63434" : C.ink,
        "font-size": 9.8, "font-weight": 700, "font-family": "JetBrains Mono, monospace",
      }, `${r.ind.toFixed(1)}%`));

      // Col 2: Math Algebra (0..100%)
      svg.appendChild(el("rect", { x: col2, y: y + 5, width: barW, height: 15, rx: 3.5, fill: "#eef1f6" }));
      svg.appendChild(el("rect", {
        x: col2, y: y + 5, width: (r.alg / 100) * barW, height: 15, rx: 3.5,
        fill: r.tag === "surg" ? "#15803d" : accent, opacity: 0.88,
      }));
      svg.appendChild(el("text", {
        x: col2 + barW + 6, y: y + 16, fill: r.tag === "surg" ? "#15803d" : C.ink,
        "font-size": 9.8, "font-weight": 700, "font-family": "JetBrains Mono, monospace",
      }, r.tag === "surg" ? `${r.alg}% ↑` : `${r.alg}%`));

      // Col 3: Mix PPL log10 bar (5 .. 10000)
      const logNorm = Math.min(1, Math.max(0.05, (Math.log10(r.mixPpl) - 0.7) / 3.3));
      svg.appendChild(el("rect", { x: col3, y: y + 5, width: barW, height: 15, rx: 3.5, fill: "#eef1f6" }));
      svg.appendChild(el("rect", {
        x: col3, y: y + 5, width: logNorm * barW, height: 15, rx: 3.5,
        fill: r.mixPpl > 50 ? "#b91c1c" : r.mixPpl > 10 ? C.gold : C.std, opacity: 0.86,
      }));
      svg.appendChild(el("text", {
        x: col3 + barW + 6, y: y + 16, fill: r.mixPpl > 50 ? "#b91c1c" : C.ink,
        "font-size": 9.6, "font-weight": 700, "font-family": "JetBrains Mono, monospace",
      }, r.mixPpl >= 100 ? r.mixPpl.toFixed(0) : r.mixPpl.toFixed(2)));
    });

    host.appendChild(svg);
  }

  /* =========================================================================
   * INTERACTIVE CONTROLS, TOC SCROLL-SPY & BIBTEX COPY
   * ========================================================================= */
  function bindControls() {
    document.querySelectorAll("[data-circuit-domain]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-circuit-domain]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        renderFig5(btn.dataset.circuitDomain);
      });
    });

    document.querySelectorAll("[data-surgery-arm]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-surgery-arm]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        renderFig6(btn.dataset.surgeryArm);
      });
    });

    const copyBtn = document.getElementById("copy-bibtex");
    if (copyBtn) {
      copyBtn.addEventListener("click", () => {
        const text = document.getElementById("bibtex-code")?.textContent || "";
        navigator.clipboard?.writeText(text).then(() => {
          copyBtn.textContent = "Copied!";
          setTimeout(() => { copyBtn.textContent = "Copy BibTeX"; }, 1800);
        });
      });
    }

    // TOC scroll spy
    const tocLinks = Array.from(document.querySelectorAll(".toc a[href^='#']"));
    const sections = tocLinks
      .map((a) => document.querySelector(a.getAttribute("href")))
      .filter(Boolean);

    if ("IntersectionObserver" in window && sections.length) {
      const obs = new IntersectionObserver((entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          tocLinks.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === `#${entry.target.id}`));
        });
      }, { rootMargin: "-15% 0px -70% 0px" });
      sections.forEach((s) => obs.observe(s));
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    renderFig1();
    renderFig2();
    renderFig3();
    renderFig4();
    renderFig5("math");
    renderFig6("sta");
    bindControls();
  });
})();
