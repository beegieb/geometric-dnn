"""Generates a standalone interactive 3D HTML viewer for Phase 1 Cl(3, 0) token & GeoGLU probes.

Usage:
    uv run python scripts/build_phase1_viz.py --root results/phase1_grok --out results/phase1_grok/viz_3d.html
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Cl(3, 0) Learned Token & GeoGLU 3D Geometry Viewer</title>
<style>
  :root { --bg:#0d1117; --panel:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:var(--bg); color:var(--text); }
  header { padding:16px 24px; border-bottom:1px solid var(--border); display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; }
  header h1 { margin:0; font-size:18px; font-weight:600; }
  .controls { display:flex; flex-wrap:wrap; gap:10px; align-items:center; }
  select, button { background:var(--panel); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 10px; font-size:13px; cursor:pointer; }
  label { font-size:12px; color:var(--muted); display:flex; flex-direction:column; gap:4px; }
  main { display:grid; grid-template-columns: 1.5fr 1fr; gap:16px; padding:16px 24px; max-width:1400px; margin:0 auto; }
  @media (max-width: 960px) { main { grid-template-columns: 1fr; } }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:16px; }
  .card h2 { margin:0 0 8px; font-size:15px; }
  canvas { width:100%; height:480px; display:block; background:#090d12; border-radius:8px; cursor:grab; }
  canvas:active { cursor:grabbing; }
  .hint { font-size:12px; color:var(--muted); margin-top:8px; }
  .legend { display:flex; gap:14px; flex-wrap:wrap; margin-top:10px; font-size:12px; }
  .dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:5px; vertical-align:middle; }
  table { width:100%; border-collapse:collapse; font-size:12px; margin-top:8px; }
  th, td { padding:5px 7px; border-bottom:1px solid var(--border); text-align:right; }
  th:first-child, td:first-child { text-align:left; }
  .bar-wrap { display:flex; height:12px; border-radius:3px; overflow:hidden; background:#21262d; min-width:110px; }
  .g0 { background:#79c0ff; } .g1 { background:#56d364; } .g2 { background:#f0883e; } .g3 { background:#bc8cff; }
  .metrics { display:grid; grid-template-columns:repeat(2,1fr); gap:8px; margin-bottom:12px; }
  .kpi { background:#0d1117; border:1px solid var(--border); border-radius:8px; padding:8px 10px; }
  .kpi .k { font-size:11px; color:var(--muted); }
  .kpi .v { font-size:16px; font-weight:600; margin-top:2px; }
</style>
</head>
<body>
<header>
  <h1>Cl(3, 0) Learned Multivector 3D Geometry Viewer</h1>
  <div class="controls">
    <label>Task<select id="taskSel"></select></label>
    <label>Arm<select id="armSel"></select></label>
    <label>Stream<select id="streamSel"></select></label>
    <label>3D Subspace<select id="subspaceSel">
      <option value="bivector_axis_3d">Grade-2 Bivector Dual Axis (e23, -e13, e12)</option>
      <option value="vector_3d">Grade-1 Vector (e1, e2, e3)</option>
    </select></label>
    <label>Head<select id="headSel"></select></label>
    <label>Centering<select id="centerSel">
      <option value="group">Center per semantic group</option>
      <option value="all">Center across all tokens</option>
      <option value="none">Raw (uncentered)</option>
    </select></label>
  </div>
</header>
<main>
  <div class="card">
    <h2 id="canvasTitle">3D Token Multivector Projection</h2>
    <canvas id="scene" width="800" height="520"></canvas>
    <div class="legend">
      <span><span class="dot" style="background:#56d364"></span>States (+x..−z)</span>
      <span><span class="dot" style="background:#f0883e"></span>Rotations (rot_x±/y±/z±)</span>
      <span><span class="dot" style="background:#bc8cff"></span>Reflections (flip_x/y/z, invert)</span>
    </div>
    <div class="hint">Drag to orbit in 3D. Dashed segments connect inverse pairs (rot_x+ ↔ rot_x−, +x ↔ −x).</div>
  </div>
  <div class="card">
    <h2>Head &amp; Pairwise 3D Angles</h2>
    <div class="metrics" id="kpis"></div>
    <div id="anglesBox"></div>
    <h2 style="margin-top:14px;">Token Grade Energy (G0 / G1 / G2 / G3)</h2>
    <div id="gradeTable"></div>
  </div>
</main>
<script>
const DATA = __DATA_JSON__;
const COLORS = { states: "#56d364", rotations: "#f0883e", reflections: "#bc8cff", other: "#58a6ff" };
const INV_PAIRS = [["rot_x+","rot_x-"],["rot_y+","rot_y-"],["rot_z+","rot_z-"],["+x","-x"],["+y","-y"],["+z","-z"]];
const ORTH_PAIRS = [["rot_x+","rot_y+"],["rot_y+","rot_z+"],["rot_x+","rot_z+"],["flip_x","flip_y"],["flip_y","flip_z"],["flip_x","flip_z"],["+x","+y"],["+y","+z"],["+x","+z"]];

const taskSel = document.getElementById("taskSel");
const armSel = document.getElementById("armSel");
const streamSel = document.getElementById("streamSel");
const subspaceSel = document.getElementById("subspaceSel");
const headSel = document.getElementById("headSel");
const centerSel = document.getElementById("centerSel");
const canvas = document.getElementById("scene");
const ctx = canvas.getContext("2d");

let yaw = 0.65, pitch = 0.35, dragging = false, lastX = 0, lastY = 0;

function fillSelect(sel, opts, keepVal) {
  const prev = keepVal ? sel.value : null;
  sel.innerHTML = "";
  opts.forEach(([val, lbl]) => {
    const o = document.createElement("option");
    o.value = val; o.textContent = lbl; sel.appendChild(o);
  });
  if (prev && opts.some(o => o[0] === prev)) sel.value = prev;
}

function getStreams(armObj) {
  const out = [["tok_emb", "Token Embeddings (tok_emb)"]];
  armObj.layers.forEach((L, i) => {
    if (L.u_static) {
      out.push([`L${i}.u_static`, `Layer ${i} GeoGLU u_static`]);
      out.push([`L${i}.v_static`, `Layer ${i} GeoGLU v_static`]);
      out.push([`L${i}.u_by_token`, `Layer ${i} GeoGLU u_by_token`]);
    }
    if (L.h_by_token) out.push([`L${i}.h_by_token`, `Layer ${i} CliffordLinear h_by_token`]);
    out.push([`L${i}.residual_by_token`, `Layer ${i} Residual by token`]);
  });
  return out;
}

function getSubProbe() {
  const armObj = DATA[taskSel.value].probes[armSel.value];
  const s = streamSel.value;
  if (s === "tok_emb") return armObj.embedding_probe;
  const [lstr, key] = s.split(".");
  return armObj.layers[parseInt(lstr.slice(1))][key];
}

function tokenGroup(tok, sub) {
  for (const [g, arr] of Object.entries(sub.groups || {})) {
    // groups in summary store count; match by token name prefix
  }
  if (tok.startsWith("rot_")) return "rotations";
  if (tok.startsWith("flip_") || tok === "invert") return "reflections";
  if (tok.startsWith("+") || tok.startsWith("-")) return "states";
  return "other";
}

function centeredVectors(sub, subspace, headIdx, mode) {
  const raw = sub.geometry_3d[subspace].map(tokHeads => tokHeads[headIdx].slice());
  const toks = sub.tokens.map(t => t.token);
  if (mode === "none") return raw;
  const out = raw.map(v => v.slice());
  if (mode === "all") {
    const m = [0,0,0];
    out.forEach(v => { m[0]+=v[0]; m[1]+=v[1]; m[2]+=v[2]; });
    m[0]/=out.length; m[1]/=out.length; m[2]/=out.length;
    return out.map(v => [v[0]-m[0], v[1]-m[1], v[2]-m[2]]);
  }
  const byG = {};
  toks.forEach((t, i) => { const g = tokenGroup(t, sub); (byG[g] ||= []).push(i); });
  Object.values(byG).forEach(ids => {
    const m = [0,0,0];
    ids.forEach(i => { m[0]+=out[i][0]; m[1]+=out[i][1]; m[2]+=out[i][2]; });
    m[0]/=ids.length; m[1]/=ids.length; m[2]/=ids.length;
    ids.forEach(i => { out[i] = [out[i][0]-m[0], out[i][1]-m[1], out[i][2]-m[2]]; });
  });
  return out;
}

function norm3(v) { return Math.hypot(v[0], v[1], v[2]); }
function angleDeg(a, b) {
  const na = norm3(a), nb = norm3(b);
  if (na < 1e-8 || nb < 1e-8) return null;
  const c = Math.max(-1, Math.min(1, (a[0]*b[0]+a[1]*b[1]+a[2]*b[2])/(na*nb)));
  return Math.acos(c) * 180 / Math.PI;
}

function refreshArms() {
  const t = DATA[taskSel.value];
  const arms = Object.keys(t.probes);
  fillSelect(armSel, arms.map(a => {
    const r = t.results.find(x => x.arm === a);
    return [a, r ? `${a} (test=${(r.test_final_acc*100).toFixed(1)}%)` : a];
  }), true);
  refreshStreams();
}

function refreshStreams() {
  const armObj = DATA[taskSel.value].probes[armSel.value];
  fillSelect(streamSel, getStreams(armObj), true);
  refreshHeads();
}

function refreshHeads() {
  const sub = getSubProbe();
  const arr = sub.geometry_3d[subspaceSel.value];
  const H = arr[0].length;
  const scores = Array.from({length: H}, (_, h) => {
    const vecs = centeredVectors(sub, subspaceSel.value, h, centerSel.value);
    const meanN = vecs.reduce((s, v) => s + norm3(v), 0) / vecs.length;
    return [h, meanN];
  }).sort((a, b) => b[1] - a[1]);
  fillSelect(headSel, scores.map(([h, n]) => [String(h), `Head ${h} (mean norm ${n.toFixed(3)})`]), false);
  render();
}

function project(v, scale, cx, cy) {
  const cyaw = Math.cos(yaw), syaw = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = v[0]*cyaw - v[2]*syaw;
  const z1 = v[0]*syaw + v[2]*cyaw;
  const y2 = v[1]*cp - z1*sp;
  const z2 = v[1]*sp + z1*cp;
  const persp = 3.2 / (3.2 - z2 * 0.45);
  return { x: cx + x1 * scale * persp, y: cy - y2 * scale * persp, z: z2 };
}

function render() {
  const sub = getSubProbe();
  const h = parseInt(headSel.value || "0");
  const vecs = centeredVectors(sub, subspaceSel.value, h, centerSel.value);
  const toks = sub.tokens.map(t => t.token);
  const idx = Object.fromEntries(toks.map((t, i) => [t, i]));

  const maxN = Math.max(1e-6, ...vecs.map(norm3));
  const W = canvas.width, Hc = canvas.height, cx = W/2, cy = Hc/2, scale = Math.min(W, Hc)*0.36;
  ctx.clearRect(0, 0, W, Hc);

  // Draw 3D coordinate axes
  const axes = [[[1.15,0,0],"X","#38414c"],[[0,1.15,0],"Y","#38414c"],[[0,0,1.15],"Z","#38414c"]];
  const o = project([0,0,0], scale, cx, cy);
  axes.forEach(([pt, lbl, col]) => {
    const p1 = project(pt, scale, cx, cy), p2 = project([-pt[0],-pt[1],-pt[2]], scale, cx, cy);
    ctx.strokeStyle = col; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(p2.x,p2.y); ctx.lineTo(p1.x,p1.y); ctx.stroke();
    ctx.fillStyle = "#6e7681"; ctx.font = "11px monospace"; ctx.fillText(lbl, p1.x+4, p1.y);
  });

  // Inverse pair dashed connectors
  ctx.setLineDash([4,4]); ctx.strokeStyle = "rgba(255,255,255,0.22)"; ctx.lineWidth = 1.2;
  INV_PAIRS.forEach(([a,b]) => {
    if (a in idx && b in idx) {
      const va = vecs[idx[a]].map(c => c/maxN), vb = vecs[idx[b]].map(c => c/maxN);
      const pa = project(va, scale, cx, cy), pb = project(vb, scale, cx, cy);
      ctx.beginPath(); ctx.moveTo(pa.x, pa.y); ctx.lineTo(pb.x, pb.y); ctx.stroke();
    }
  });
  ctx.setLineDash([]);

  // Sort tokens back-to-front by projected z
  const items = toks.map((tok, i) => {
    const vn = vecs[i].map(c => c/maxN);
    return { tok, i, p: project(vn, scale, cx, cy), col: COLORS[tokenGroup(tok, sub)] };
  }).sort((a, b) => a.p.z - b.p.z);

  items.forEach(({tok, p, col}) => {
    ctx.strokeStyle = col; ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(o.x, o.y); ctx.lineTo(p.x, p.y); ctx.stroke();
    ctx.fillStyle = col; ctx.beginPath(); ctx.arc(p.x, p.y, 5, 0, Math.PI*2); ctx.fill();
    ctx.fillStyle = "#e6edf3"; ctx.font = "12px monospace"; ctx.fillText(tok, p.x + 8, p.y + 4);
  });

  // Update KPIs & angle table
  const r = DATA[taskSel.value].results.find(x => x.arm === armSel.value);
  const hs = sub.heads_summary[h];
  document.getElementById("kpis").innerHTML = `
    <div class="kpi"><div class="k">Test Final / All Acc</div><div class="v">${r ? (r.test_final_acc*100).toFixed(1)+"% / "+(r.test_all_acc*100).toFixed(1)+"%" : "—"}</div></div>
    <div class="kpi"><div class="k">Versor Res (Rand 0.586)</div><div class="v">${sub.global.versor_residual.toFixed(3)}</div></div>
    <div class="kpi"><div class="k">Head ${h} Grade Entropy</div><div class="v">${hs ? hs.grade_entropy.toFixed(3) : "—"}</div></div>
    <div class="kpi"><div class="k">Head ${h} Comm Ratio</div><div class="v">${hs ? hs.commutator_ratio.toFixed(3) : "—"}</div></div>
  `;

  const pairRows = [];
  INV_PAIRS.forEach(([a,b]) => {
    if (a in idx && b in idx) {
      const deg = angleDeg(vecs[idx[a]], vecs[idx[b]]);
      pairRows.push(`<tr><td>${a} ↔ ${b}</td><td>Inverse (180°)</td><td><b>${deg !== null ? deg.toFixed(1)+"°" : "—"}</b></td></tr>`);
    }
  });
  ORTH_PAIRS.forEach(([a,b]) => {
    if (a in idx && b in idx) {
      const deg = angleDeg(vecs[idx[a]], vecs[idx[b]]);
      pairRows.push(`<tr><td>${a} ⟂ ${b}</td><td>Orthogonal (90°)</td><td><b>${deg !== null ? deg.toFixed(1)+"°" : "—"}</b></td></tr>`);
    }
  });
  document.getElementById("anglesBox").innerHTML = `<table><thead><tr><th>Pair</th><th>Ideal</th><th>Learned</th></tr></thead><tbody>${pairRows.join("")}</tbody></table>`;

  const gRows = sub.tokens.map(t => {
    const [g0,g1,g2,g3] = t.grade_energy;
    return `<tr><td><code>${t.token}</code></td><td>${(t.even_fraction*100).toFixed(0)}%</td><td>${t.versor_residual.toFixed(2)}</td><td><div class="bar-wrap"><div class="g0" style="width:${g0*100}%"></div><div class="g1" style="width:${g1*100}%"></div><div class="g2" style="width:${g2*100}%"></div><div class="g3" style="width:${g3*100}%"></div></div></td></tr>`;
  }).join("");
  document.getElementById("gradeTable").innerHTML = `<table><thead><tr><th>Token</th><th>Even</th><th>VRes</th><th>G0 / G1 / G2 / G3</th></tr></thead><tbody>${gRows}</tbody></table>`;
}

canvas.addEventListener("mousedown", e => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
window.addEventListener("mouseup", () => dragging = false);
window.addEventListener("mousemove", e => {
  if (!dragging) return;
  yaw += (e.clientX - lastX) * 0.01;
  pitch = Math.max(-1.4, Math.min(1.4, pitch + (e.clientY - lastY) * 0.01));
  lastX = e.clientX; lastY = e.clientY;
  render();
});

[taskSel, armSel, streamSel, subspaceSel, headSel, centerSel].forEach(el => {
  el.addEventListener("change", () => {
    if (el === taskSel) refreshArms();
    else if (el === armSel) refreshStreams();
    else if (el === streamSel || el === subspaceSel || el === centerSel) refreshHeads();
    else render();
  });
});

fillSelect(taskSel, Object.keys(DATA).map(k => [k, k]), false);
refreshArms();
// Default to dense-geoglu L0.u_static so the 3D rotation axes show immediately!
if ([...armSel.options].some(o => o.value === "dense-geoglu")) {
  armSel.value = "dense-geoglu";
  refreshStreams();
  if ([...streamSel.options].some(o => o.value === "L0.u_static")) {
    streamSel.value = "L0.u_static";
    refreshHeads();
  }
}
</script>
</body>
</html>
"""


def _trim_subprobe(sub: dict, max_heads: int = 24) -> dict:
    """Keeps up to ``max_heads`` highest-norm heads in ``geometry_3d`` so HTML stays lightweight."""
    if not isinstance(sub, dict) or "geometry_3d" not in sub:
        return sub
    g3 = sub["geometry_3d"]
    vec = g3["vector_3d"]  # (V, H, 3)
    biv = g3["bivector_axis_3d"]
    h_tot = len(vec[0]) if vec else 0
    if h_tot <= max_heads:
        return sub
    # Rank heads by combined vector + bivector norm across tokens.
    scores = []
    for h in range(h_tot):
        s = sum(
            (vec[v][h][0] ** 2 + vec[v][h][1] ** 2 + vec[v][h][2] ** 2)
            + (biv[v][h][0] ** 2 + biv[v][h][1] ** 2 + biv[v][h][2] ** 2)
            for v in range(len(vec))
        )
        scores.append((s, h))
    keep = [h for _, h in sorted(scores, reverse=True)[:max_heads]]
    out = dict(sub)
    out["heads_summary"] = [sub["heads_summary"][h] for h in keep]
    out["geometry_3d"] = {
        "vector_3d": [[tok[h] for h in keep] for tok in vec],
        "bivector_axis_3d": [[tok[h] for h in keep] for tok in biv],
    }
    return out


def _trim_arm_probe(arm_probe: dict, max_heads: int = 24) -> dict:
    out = dict(arm_probe)
    out["embedding_probe"] = _trim_subprobe(arm_probe["embedding_probe"], max_heads)
    new_layers = []
    for layer in arm_probe["layers"]:
        nl = dict(layer)
        for key in ("u_static", "v_static", "u_by_token", "v_by_token", "h_by_token", "residual_by_token"):
            if key in nl:
                nl[key] = _trim_subprobe(nl[key], max_heads)
        new_layers.append(nl)
    out["layers"] = new_layers
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build interactive 3D HTML viewer for Phase 1 probes")
    parser.add_argument("--root", type=Path, default=Path("results/phase1_grok"))
    parser.add_argument("--out", type=Path, default=Path("results/phase1_grok/viz_3d.html"))
    args = parser.parse_args()

    payload = {}
    for sub in sorted(args.root.iterdir()):
        if not sub.is_dir():
            continue
        pfile = sub / "internal_probes.json"
        rfile = sub / "results.json"
        if pfile.exists() and rfile.exists():
            raw_probes = json.loads(pfile.read_text())
            payload[sub.name] = {
                "results": json.loads(rfile.read_text()),
                "probes": {arm: _trim_arm_probe(p) for arm, p in raw_probes.items()},
            }

    if not payload:
        raise SystemExit(f"No internal_probes.json found under {args.root}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(payload)))
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1024:.1f} KB) with tasks: {list(payload)}")


if __name__ == "__main__":
    main()
