"""Generates a standalone interactive 3D HTML viewer for SCAN English-word Cl(3, 0) multivector probes.

Usage:
    uv run python scripts/build_scan_viz.py --root results/phase2_scan --out results/phase2_scan/viz_scan_3d.html
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_phase1_viz import _trim_arm_probe

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>SCAN English Vocabulary — Cl(3, 0) 3D Multivector Viewer</title>
<style>
  :root { --bg:#0d1117; --panel:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; background:var(--bg); color:var(--text); }
  header { padding:16px 24px; border-bottom:1px solid var(--border); display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; }
  header h1 { margin:0; font-size:18px; font-weight:600; }
  .controls { display:flex; flex-wrap:wrap; gap:10px; align-items:center; }
  select { background:var(--panel); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 10px; font-size:13px; cursor:pointer; }
  label { font-size:12px; color:var(--muted); display:flex; flex-direction:column; gap:4px; }
  main { display:grid; grid-template-columns:1.45fr 1fr; gap:16px; padding:16px 24px; max-width:1420px; margin:0 auto; }
  @media (max-width:960px) { main { grid-template-columns:1fr; } }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:16px; }
  .card h2 { margin:0 0 8px; font-size:15px; }
  canvas { width:100%; height:490px; display:block; background:#090d12; border-radius:8px; cursor:grab; }
  canvas:active { cursor:grabbing; }
  .hint { font-size:12px; color:var(--muted); margin-top:8px; }
  .legend { display:flex; gap:12px; flex-wrap:wrap; margin-top:10px; font-size:12px; }
  .dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:5px; vertical-align:middle; }
  table { width:100%; border-collapse:collapse; font-size:12px; margin-top:8px; }
  th, td { padding:5px 7px; border-bottom:1px solid var(--border); text-align:right; }
  th:first-child, td:first-child { text-align:left; }
  .bar-wrap { display:flex; height:12px; border-radius:3px; overflow:hidden; background:#21262d; min-width:110px; }
  .g0 { background:#79c0ff; } .g1 { background:#56d364; } .g2 { background:#f0883e; } .g3 { background:#bc8cff; }
  .metrics { display:grid; grid-template-columns:repeat(2,1fr); gap:8px; margin-bottom:12px; }
  .kpi { background:#0d1117; border:1px solid var(--border); border-radius:8px; padding:8px 10px; }
  .kpi .k { font-size:11px; color:var(--muted); }
  .kpi .v { font-size:15px; font-weight:600; margin-top:2px; }
</style>
</head>
<body>
<header>
  <h1>SCAN English Vocabulary — Cl(3, 0) 3D Multivector Viewer</h1>
  <div class="controls">
    <label>Split<select id="splitSel"></select></label>
    <label>Arm<select id="armSel"></select></label>
    <label>Stream<select id="streamSel"></select></label>
    <label>3D Subspace<select id="subspaceSel">
      <option value="bivector_axis_3d">Grade-2 Bivector Dual Axis (e23, -e13, e12)</option>
      <option value="vector_3d">Grade-1 Vector (e1, e2, e3)</option>
    </select></label>
    <label>Head<select id="headSel"></select></label>
    <label>Tokens<select id="filterSel">
      <option value="english">13 English Command Words</option>
      <option value="all">All Tokens (incl. Actions)</option>
    </select></label>
  </div>
</header>
<main>
  <div class="card">
    <h2>3D English Word Geometry (Centered)</h2>
    <canvas id="scene" width="820" height="520"></canvas>
    <div class="legend">
      <span><span class="dot" style="background:#56d364"></span>Verbs (walk/look/run/jump/turn)</span>
      <span><span class="dot" style="background:#f0883e"></span>Directions (left/right)</span>
      <span><span class="dot" style="background:#bc8cff"></span>Spatial Mods (opposite/around)</span>
      <span><span class="dot" style="background:#58a6ff"></span>Repeat Mods (twice/thrice)</span>
      <span><span class="dot" style="background:#f778ba"></span>Conjunctions (and/after)</span>
      <span><span class="dot" style="background:#8b949e"></span>Actions (I_*)</span>
    </div>
    <div class="hint">Drag to orbit in 3D. Dashed connectors highlight semantic pairs (left↔right, and↔after, twice↔thrice, opposite↔around).</div>
  </div>
  <div class="card">
    <h2>Linguistic Pairs &amp; Grade Energy</h2>
    <div class="metrics" id="kpis"></div>
    <div id="anglesBox"></div>
    <h2 style="margin-top:14px;">English Word Grade Energy (G0 / G1 / G2 / G3)</h2>
    <div id="gradeTable"></div>
  </div>
</main>
<script>
const DATA = __DATA_JSON__;
const GROUPS = {
  verbs: ["walk","look","run","jump","turn"],
  directions: ["left","right"],
  spatial_mods: ["opposite","around"],
  repeat_mods: ["twice","thrice"],
  conjunctions: ["and","after"],
  actions: ["I_WALK","I_LOOK","I_RUN","I_JUMP","I_TURN_LEFT","I_TURN_RIGHT"],
};
const COLORS = {
  verbs: "#56d364", directions: "#f0883e", spatial_mods: "#bc8cff",
  repeat_mods: "#58a6ff", conjunctions: "#f778ba", actions: "#8b949e", other: "#6e7681"
};
const PAIRS = [
  ["left","right","Antonym Directions"],
  ["and","after","Order Conjunctions"],
  ["twice","thrice","Repeat Multipliers"],
  ["opposite","around","Spatial Modifiers"],
  ["walk","run","Primitive Verbs"],
  ["walk","jump","Primitive Verbs"],
  ["run","jump","Primitive Verbs"],
];

const splitSel = document.getElementById("splitSel");
const armSel = document.getElementById("armSel");
const streamSel = document.getElementById("streamSel");
const subspaceSel = document.getElementById("subspaceSel");
const headSel = document.getElementById("headSel");
const filterSel = document.getElementById("filterSel");
const canvas = document.getElementById("scene");
const ctx = canvas.getContext("2d");

let yaw = 0.65, pitch = 0.35, dragging = false, lastX = 0, lastY = 0;

function tokenGroup(tok) {
  for (const [g, list] of Object.entries(GROUPS)) if (list.includes(tok)) return g;
  return "other";
}
function isEnglish(tok) { return !tok.startsWith("<") && !tok.startsWith("I_"); }
function fillSelect(sel, opts, keep) {
  const prev = keep ? sel.value : null;
  sel.innerHTML = "";
  opts.forEach(([v, l]) => { const o = document.createElement("option"); o.value = v; o.textContent = l; sel.appendChild(o); });
  if (prev && opts.some(o => o[0] === prev)) sel.value = prev;
}
function getStreams(armObj) {
  const out = [["tok_emb", "Token Embeddings (tok_emb)"]];
  armObj.layers.forEach((L, i) => {
    if (L.u_by_token) {
      out.push([`L${i}.u_by_token`, `Layer ${i} GeoGLU u_by_token`]);
      out.push([`L${i}.v_by_token`, `Layer ${i} GeoGLU v_by_token`]);
      out.push([`L${i}.u_static`, `Layer ${i} GeoGLU u_static`]);
    }
    out.push([`L${i}.residual_by_token`, `Layer ${i} Residual by token`]);
  });
  return out;
}
function getSub() {
  const armObj = DATA[splitSel.value].probes[armSel.value];
  const s = streamSel.value;
  if (s === "tok_emb") return armObj.embedding_probe;
  const [lstr, key] = s.split(".");
  return armObj.layers[parseInt(lstr.slice(1))][key];
}
function norm3(v) { return Math.hypot(v[0], v[1], v[2]); }
function angleDeg(a, b) {
  const na = norm3(a), nb = norm3(b);
  if (na < 1e-8 || nb < 1e-8) return null;
  return Math.acos(Math.max(-1, Math.min(1, (a[0]*b[0]+a[1]*b[1]+a[2]*b[2])/(na*nb)))) * 180 / Math.PI;
}
function centeredForHead(sub, subspace, h) {
  const toks = sub.tokens.map(t => t.token);
  const raw = sub.geometry_3d[subspace].map(th => th[h].slice());
  const engIds = toks.map((t, i) => isEnglish(t) ? i : -1).filter(i => i >= 0);
  const m = [0,0,0];
  engIds.forEach(i => { m[0]+=raw[i][0]; m[1]+=raw[i][1]; m[2]+=raw[i][2]; });
  m[0]/=engIds.length; m[1]/=engIds.length; m[2]/=engIds.length;
  return raw.map(v => [v[0]-m[0], v[1]-m[1], v[2]-m[2]]);
}
function refreshArms() {
  const s = DATA[splitSel.value];
  fillSelect(armSel, Object.keys(s.probes).map(a => {
    const r = s.results.find(x => x.arm === a);
    return [a, r ? `${a} (exact=${(r.test_gen_exact_acc*100).toFixed(1)}%, tok=${(r.test_tok_acc*100).toFixed(1)}%)` : a];
  }), true);
  refreshStreams();
}
function refreshStreams() {
  fillSelect(streamSel, getStreams(DATA[splitSel.value].probes[armSel.value]), true);
  refreshHeads();
}
function refreshHeads() {
  const sub = getSub();
  const toks = sub.tokens.map(t => t.token);
  const engIds = toks.map((t, i) => isEnglish(t) ? i : -1).filter(i => i >= 0);
  const H = sub.geometry_3d[subspaceSel.value][0].length;
  const ranked = Array.from({length: H}, (_, h) => {
    const vecs = centeredForHead(sub, subspaceSel.value, h);
    const meanN = engIds.reduce((s, i) => s + norm3(vecs[i]), 0) / engIds.length;
    return [h, meanN];
  }).sort((a, b) => b[1] - a[1]);
  fillSelect(headSel, ranked.map(([h, n]) => [String(h), `Head ${h} (English mean norm ${n.toFixed(3)})`]), false);
  render();
}
function project(v, scale, cx, cy) {
  const cyaw = Math.cos(yaw), syaw = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = v[0]*cyaw - v[2]*syaw, z1 = v[0]*syaw + v[2]*cyaw;
  const y2 = v[1]*cp - z1*sp, z2 = v[1]*sp + z1*cp;
  const persp = 3.2 / (3.2 - z2 * 0.45);
  return { x: cx + x1*scale*persp, y: cy - y2*scale*persp, z: z2 };
}
function render() {
  const sub = getSub();
  const h = parseInt(headSel.value || "0");
  const toks = sub.tokens.map(t => t.token);
  const idx = Object.fromEntries(toks.map((t, i) => [t, i]));
  const vecs = centeredForHead(sub, subspaceSel.value, h);
  const keepIds = toks.map((t, i) => (filterSel.value === "english" ? isEnglish(t) : !t.startsWith("<")) ? i : -1).filter(i => i >= 0);
  const maxN = Math.max(1e-6, ...keepIds.map(i => norm3(vecs[i])));

  const W = canvas.width, Hc = canvas.height, cx = W/2, cy = Hc/2, scale = Math.min(W, Hc)*0.36;
  ctx.clearRect(0, 0, W, Hc);
  const o = project([0,0,0], scale, cx, cy);
  [[[1.15,0,0],"X"],[[0,1.15,0],"Y"],[[0,0,1.15],"Z"]].forEach(([pt, lbl]) => {
    const p1 = project(pt, scale, cx, cy), p2 = project([-pt[0],-pt[1],-pt[2]], scale, cx, cy);
    ctx.strokeStyle = "#30363d"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(p2.x,p2.y); ctx.lineTo(p1.x,p1.y); ctx.stroke();
    ctx.fillStyle = "#6e7681"; ctx.font = "11px monospace"; ctx.fillText(lbl, p1.x+4, p1.y);
  });

  ctx.setLineDash([4,4]); ctx.strokeStyle = "rgba(255,255,255,0.22)"; ctx.lineWidth = 1.2;
  PAIRS.slice(0, 4).forEach(([a,b]) => {
    if (a in idx && b in idx) {
      const pa = project(vecs[idx[a]].map(c => c/maxN), scale, cx, cy);
      const pb = project(vecs[idx[b]].map(c => c/maxN), scale, cx, cy);
      ctx.beginPath(); ctx.moveTo(pa.x, pa.y); ctx.lineTo(pb.x, pb.y); ctx.stroke();
    }
  });
  ctx.setLineDash([]);

  const items = keepIds.map(i => ({
    tok: toks[i], p: project(vecs[i].map(c => c/maxN), scale, cx, cy), col: COLORS[tokenGroup(toks[i])]
  })).sort((a, b) => a.p.z - b.p.z);

  items.forEach(({tok, p, col}) => {
    ctx.strokeStyle = col; ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(o.x, o.y); ctx.lineTo(p.x, p.y); ctx.stroke();
    ctx.fillStyle = col; ctx.beginPath(); ctx.arc(p.x, p.y, 5.2, 0, Math.PI*2); ctx.fill();
    ctx.fillStyle = "#e6edf3"; ctx.font = "12px monospace"; ctx.fillText(tok, p.x + 8, p.y + 4);
  });

  const r = DATA[splitSel.value].results.find(x => x.arm === armSel.value);
  const hs = sub.heads_summary[h];
  document.getElementById("kpis").innerHTML = `
    <div class="kpi"><div class="k">Test Exact / Tok Acc</div><div class="v">${r ? (r.test_gen_exact_acc*100).toFixed(1)+"% / "+(r.test_tok_acc*100).toFixed(1)+"%" : "—"}</div></div>
    <div class="kpi"><div class="k">Versor Res (Rand 0.586)</div><div class="v">${sub.global.versor_residual.toFixed(3)}</div></div>
    <div class="kpi"><div class="k">Head ${h} G1+G2 Energy</div><div class="v">${hs ? ((hs.grade_energy[1]+hs.grade_energy[2])*100).toFixed(1)+"%" : "—"}</div></div>
    <div class="kpi"><div class="k">Head ${h} Comm Ratio</div><div class="v">${hs ? hs.commutator_ratio.toFixed(3) : "—"}</div></div>
  `;

  const pRows = PAIRS.map(([a,b,role]) => {
    const deg = angleDeg(vecs[idx[a]], vecs[idx[b]]);
    return `<tr><td><code>${a}</code> ↔ <code>${b}</code></td><td>${role}</td><td><b>${deg !== null ? deg.toFixed(1)+"°" : "—"}</b></td></tr>`;
  }).join("");
  document.getElementById("anglesBox").innerHTML = `<table><thead><tr><th>Word Pair</th><th>Role</th><th>Angle</th></tr></thead><tbody>${pRows}</tbody></table>`;

  const gRows = sub.tokens.filter(t => isEnglish(t.token)).map(t => {
    const [g0,g1,g2,g3] = t.grade_energy;
    return `<tr><td><code>${t.token}</code></td><td>${(t.even_fraction*100).toFixed(0)}%</td><td>${((g1+g2)*100).toFixed(0)}%</td><td><div class="bar-wrap"><div class="g0" style="width:${g0*100}%"></div><div class="g1" style="width:${g1*100}%"></div><div class="g2" style="width:${g2*100}%"></div><div class="g3" style="width:${g3*100}%"></div></div></td></tr>`;
  }).join("");
  document.getElementById("gradeTable").innerHTML = `<table><thead><tr><th>Word</th><th>Even</th><th>G1+G2</th><th>G0 / G1 / G2 / G3</th></tr></thead><tbody>${gRows}</tbody></table>`;
}

canvas.addEventListener("mousedown", e => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
window.addEventListener("mouseup", () => dragging = false);
window.addEventListener("mousemove", e => {
  if (!dragging) return;
  yaw += (e.clientX - lastX)*0.01;
  pitch = Math.max(-1.4, Math.min(1.4, pitch + (e.clientY - lastY)*0.01));
  lastX = e.clientX; lastY = e.clientY;
  render();
});

[splitSel, armSel, streamSel, subspaceSel, headSel, filterSel].forEach(el => {
  el.addEventListener("change", () => {
    if (el === splitSel) refreshArms();
    else if (el === armSel) refreshStreams();
    else if (el === streamSel || el === subspaceSel) refreshHeads();
    else render();
  });
});

fillSelect(splitSel, Object.keys(DATA).map(k => [k, k]), false);
refreshArms();
if ([...armSel.options].some(o => o.value === "dense-geoglu")) {
  armSel.value = "dense-geoglu";
  refreshStreams();
  if ([...streamSel.options].some(o => o.value === "L1.u_by_token")) {
    streamSel.value = "L1.u_by_token";
    refreshHeads();
  }
}
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build interactive 3D HTML viewer for SCAN probes")
    parser.add_argument("--root", type=Path, default=Path("results/phase2_scan"))
    parser.add_argument("--out", type=Path, default=Path("results/phase2_scan/viz_scan_3d.html"))
    args = parser.parse_args()

    payload = {}
    for sub in sorted(args.root.iterdir()):
        if not sub.is_dir():
            continue
        split = sub.name
        pfile = sub / f"{split}_internal_probes.json"
        rfile = sub / f"{split}_results_probe_seed.json"
        if pfile.exists() and rfile.exists():
            raw = json.loads(pfile.read_text())
            payload[split] = {
                "results": json.loads(rfile.read_text()),
                "probes": {arm: _trim_arm_probe(p, max_heads=32) for arm, p in raw.items()},
            }
    if not payload:
        raise SystemExit(f"No SCAN internal probe JSON files found under {args.root}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(payload)))
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1024:.1f} KB) with splits: {list(payload)}")


if __name__ == "__main__":
    main()
