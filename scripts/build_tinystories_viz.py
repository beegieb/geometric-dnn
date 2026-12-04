"""Generates a standalone interactive 3D HTML viewer for Phase 2B TinyStories English-word probes.

Usage:
    uv run python scripts/build_tinystories_viz.py --root results/phase2_tinystories --out results/phase2_tinystories/viz_tinystories_3d.html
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
<title>TinyStories Nano-LM — Cl(3, 0) 3D English Word Geometry</title>
<style>
  :root { --bg:#0d1117; --panel:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; background:var(--bg); color:var(--text); }
  header { padding:14px 22px; border-bottom:1px solid var(--border); display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; }
  header h1 { margin:0; font-size:17px; font-weight:600; }
  .controls { display:flex; flex-wrap:wrap; gap:10px; align-items:center; }
  select { background:var(--panel); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 10px; font-size:13px; cursor:pointer; }
  label { font-size:11px; color:var(--muted); display:flex; flex-direction:column; gap:3px; }
  main { display:grid; grid-template-columns:1.5fr 1fr; gap:16px; padding:16px 22px; max-width:1440px; margin:0 auto; }
  @media (max-width:980px) { main { grid-template-columns:1fr; } }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:15px; }
  .card h2 { margin:0 0 8px; font-size:14px; }
  canvas { width:100%; height:510px; display:block; background:#090d12; border-radius:8px; cursor:grab; }
  canvas:active { cursor:grabbing; }
  .legend { display:flex; gap:10px; flex-wrap:wrap; margin-top:10px; font-size:11.5px; }
  .dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:4px; vertical-align:middle; }
  .hint { font-size:11.5px; color:var(--muted); margin-top:6px; }
  table { width:100%; border-collapse:collapse; font-size:12px; margin-top:6px; }
  th, td { padding:4px 6px; border-bottom:1px solid var(--border); text-align:right; }
  th:first-child, td:first-child { text-align:left; }
  .bar-wrap { display:flex; height:11px; border-radius:3px; overflow:hidden; background:#21262d; min-width:100px; }
  .g0 { background:#79c0ff; } .g1 { background:#56d364; } .g2 { background:#f0883e; } .g3 { background:#bc8cff; }
  .metrics { display:grid; grid-template-columns:repeat(2,1fr); gap:8px; margin-bottom:10px; }
  .kpi { background:#0d1117; border:1px solid var(--border); border-radius:8px; padding:8px 10px; }
  .kpi .k { font-size:11px; color:var(--muted); }
  .kpi .v { font-size:15px; font-weight:600; margin-top:2px; }
</style>
</head>
<body>
<header>
  <h1>TinyStories 3.1M Nano-LM — Cl(3, 0) 3D Word Geometry</h1>
  <div class="controls">
    <label>Arm<select id="armSel"></select></label>
    <label>Stream<select id="streamSel"></select></label>
    <label>3D Subspace<select id="subspaceSel">
      <option value="vector_3d">Grade-1 Vector (e1, e2, e3)</option>
      <option value="bivector_axis_3d">Grade-2 Bivector Axis (e23, -e13, e12)</option>
    </select></label>
    <label>Head<select id="headSel"></select></label>
    <label>Focus Subset<select id="subsetSel">
      <option value="antonyms">Antonym &amp; Analogy Words (24)</option>
      <option value="spatial_logic">Spatial + Negation + Conjunctions</option>
      <option value="entities_verbs">Characters + Motion Verbs + Emotions</option>
      <option value="all">All Curated TinyStories Words</option>
    </select></label>
  </div>
</header>
<main>
  <div class="card">
    <h2>3D Learned English Word Projection (Centered)</h2>
    <canvas id="scene" width="840" height="530"></canvas>
    <div class="legend" id="legend"></div>
    <div class="hint">Drag to orbit in 3D. Dashed connectors link semantic antonym/analogy pairs (boy↔girl, he↔she, dad↔mom, big↔small, happy↔sad, up↔down, in↔out, before↔after).</div>
  </div>
  <div class="card">
    <h2>3D Analogies &amp; POS Grade Spectra</h2>
    <div class="metrics" id="kpis"></div>
    <div id="analogyBox"></div>
    <h2 style="margin-top:14px;">POS Group Grade Energy (G0 / G1 / G2 / G3)</h2>
    <div id="posTable"></div>
  </div>
</main>
<script>
const DATA = __DATA_JSON__;
const GROUPS = {
  characters: ["girl","boy","dog","cat","mom","dad","bird","bear","frog","king","princess","rabbit"],
  objects: ["ball","box","tree","house","car","cake","book","hat","toy","bed","door","park"],
  motion_verbs: ["ran","walked","jumped","flew","climbed","played","danced","pushed","pulled","swam"],
  emotion_adj: ["happy","sad","angry","scared","excited","kind","brave","tired","hungry","glad"],
  size_color_adj: ["big","small","little","tall","short","red","blue","green","yellow","shiny"],
  spatial_preps: ["in","on","under","over","into","out","up","down","near","behind","inside","outside"],
  negation_logic: ["not","no","never","nothing","nobody","without"],
  temporal_conj: ["and","but","because","before","after","then","when","while","until","so"],
  pronouns: ["he","she","it","they","we","you","i","him","her","them"],
};
const COLORS = {
  characters:"#56d364", objects:"#39c5cf", motion_verbs:"#f0883e", emotion_adj:"#f778ba",
  size_color_adj:"#d29922", spatial_preps:"#58a6ff", negation_logic:"#ff7b72",
  temporal_conj:"#bc8cff", pronouns:"#a5d6ff", other:"#8b949e"
};
const ANTONYMS = [
  ["boy","girl"],["he","she"],["dad","mom"],["big","small"],["happy","sad"],
  ["up","down"],["in","out"],["inside","outside"],["over","under"],["before","after"],["day","night"],["hot","cold"]
];
const ANALOGIES = [
  ["boy","girl","he","she","Gender (noun ↔ pron)"],
  ["boy","girl","dad","mom","Gender (child ↔ parent)"],
  ["up","down","over","under","Vertical axis"],
  ["in","out","inside","outside","Containment"],
];

document.getElementById("legend").innerHTML = Object.entries(COLORS).filter(([k])=>k!=="other")
  .map(([k,c]) => `<span><span class="dot" style="background:${c}"></span>${k}</span>`).join("");

const armSel = document.getElementById("armSel");
const streamSel = document.getElementById("streamSel");
const subspaceSel = document.getElementById("subspaceSel");
const headSel = document.getElementById("headSel");
const subsetSel = document.getElementById("subsetSel");
const canvas = document.getElementById("scene");
const ctx = canvas.getContext("2d");

let yaw = 0.65, pitch = 0.35, dragging = false, lastX = 0, lastY = 0;

function tokenGroup(tok) {
  for (const [g, list] of Object.entries(GROUPS)) if (list.includes(tok)) return g;
  return "other";
}
function fillSelect(sel, opts, keep) {
  const prev = keep ? sel.value : null;
  sel.innerHTML = "";
  opts.forEach(([v, l]) => { const o = document.createElement("option"); o.value = v; o.textContent = l; sel.appendChild(o); });
  if (prev && opts.some(o => o[0] === prev)) sel.value = prev;
}
function getStreams(armObj) {
  const out = [["tok_emb", "Token Embeddings (tok_emb)"]];
  armObj.layers.forEach((L, i) => {
    if (L.u_static) {
      out.push([`L${i}.u_static`, `Layer ${i} GeoGLU u_static`]);
      out.push([`L${i}.v_static`, `Layer ${i} GeoGLU v_static`]);
    }
    out.push([`L${i}.residual_by_token`, `Layer ${i} Residual`]);
  });
  return out;
}
function getSub() {
  const armObj = DATA.probes[armSel.value];
  const s = streamSel.value;
  if (s === "tok_emb") return armObj.embedding_probe;
  const [lstr, key] = s.split(".");
  return armObj.layers[parseInt(lstr.slice(1))][key];
}
function norm3(v) { return Math.hypot(v[0], v[1], v[2]); }
function dot3(a, b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
function sub3(a, b) { return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]; }
function cos3(a, b) {
  const d = norm3(a)*norm3(b);
  return d < 1e-8 ? null : dot3(a, b)/d;
}
function subsetPredicate(tok) {
  const mode = subsetSel.value;
  if (mode === "all") return true;
  if (mode === "antonyms") return ANTONYMS.some(([a,b]) => tok===a || tok===b);
  const g = tokenGroup(tok);
  if (mode === "spatial_logic") return ["spatial_preps","negation_logic","temporal_conj"].includes(g);
  if (mode === "entities_verbs") return ["characters","motion_verbs","emotion_adj"].includes(g);
  return true;
}
function refreshStreams() {
  fillSelect(streamSel, getStreams(DATA.probes[armSel.value]), true);
  refreshHeads();
}
function refreshHeads() {
  const sub = getSub();
  const H = sub.geometry_3d[subspaceSel.value][0].length;
  const toks = sub.tokens.map(t => t.token);
  const idx = Object.fromEntries(toks.map((t,i)=>[t,i]));
  // Rank heads by average analogy cosine (or energy if no analogy words)
  const opts = Array.from({length: H}, (_, h) => {
    const raw = sub.geometry_3d[subspaceSel.value].map(th => th[h]);
    let score = 0, cnt = 0;
    ANALOGIES.forEach(([a,b,c,d]) => {
      if (a in idx && b in idx && c in idx && d in idx) {
        const cs = cos3(sub3(raw[idx[a]], raw[idx[b]]), sub3(raw[idx[c]], raw[idx[d]]));
        if (cs !== null) { score += cs; cnt++; }
      }
    });
    const avg = cnt ? score/cnt : 0;
    return [h, avg];
  }).sort((a,b) => b[1] - a[1]);
  fillSelect(headSel, opts.map(([h, s]) => [String(h), `Head #${h} (analogy cos ${s.toFixed(2)})`]), false);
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
  const idx = Object.fromEntries(toks.map((t,i)=>[t,i]));
  const raw = sub.geometry_3d[subspaceSel.value].map(th => th[h]);
  const keepIds = toks.map((t,i) => subsetPredicate(t) ? i : -1).filter(i => i >= 0);

  const m = [0,0,0];
  keepIds.forEach(i => { m[0]+=raw[i][0]; m[1]+=raw[i][1]; m[2]+=raw[i][2]; });
  m[0]/=keepIds.length; m[1]/=keepIds.length; m[2]/=keepIds.length;
  const vecs = raw.map(v => [v[0]-m[0], v[1]-m[1], v[2]-m[2]]);
  const maxN = Math.max(1e-6, ...keepIds.map(i => norm3(vecs[i])));

  const W = canvas.width, Hc = canvas.height, cx = W/2, cy = Hc/2, scale = Math.min(W, Hc)*0.37;
  ctx.clearRect(0, 0, W, Hc);
  const o = project([0,0,0], scale, cx, cy);
  [[[1.15,0,0],"X"],[[0,1.15,0],"Y"],[[0,0,1.15],"Z"]].forEach(([pt, lbl]) => {
    const p1 = project(pt, scale, cx, cy), p2 = project([-pt[0],-pt[1],-pt[2]], scale, cx, cy);
    ctx.strokeStyle = "#30363d"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(p2.x,p2.y); ctx.lineTo(p1.x,p1.y); ctx.stroke();
    ctx.fillStyle = "#6e7681"; ctx.font = "11px monospace"; ctx.fillText(lbl, p1.x+4, p1.y);
  });

  ctx.setLineDash([4,4]); ctx.strokeStyle = "rgba(255,255,255,0.28)"; ctx.lineWidth = 1.2;
  ANTONYMS.forEach(([a,b]) => {
    if (a in idx && b in idx && subsetPredicate(a) && subsetPredicate(b)) {
      const pa = project(vecs[idx[a]].map(c => c/maxN), scale, cx, cy);
      const pb = project(vecs[idx[b]].map(c => c/maxN), scale, cx, cy);
      ctx.beginPath(); ctx.moveTo(pa.x, pa.y); ctx.lineTo(pb.x, pb.y); ctx.stroke();
    }
  });
  ctx.setLineDash([]);

  const items = keepIds.map(i => ({
    tok: toks[i], p: project(vecs[i].map(c => c/maxN), scale, cx, cy), col: COLORS[tokenGroup(toks[i])]
  })).sort((a,b) => a.p.z - b.p.z);

  items.forEach(({tok, p, col}) => {
    ctx.strokeStyle = col + "66"; ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(o.x, o.y); ctx.lineTo(p.x, p.y); ctx.stroke();
    ctx.fillStyle = col; ctx.beginPath(); ctx.arc(p.x, p.y, 4.8, 0, Math.PI*2); ctx.fill();
    ctx.fillStyle = "#e6edf3"; ctx.font = "11.5px monospace"; ctx.fillText(tok, p.x + 7, p.y + 4);
  });

  const stats = DATA.summary[armSel.value];
  const hs = sub.heads_summary[h];
  document.getElementById("kpis").innerHTML = `
    <div class="kpi"><div class="k">Best Val PPL (2-seed)</div><div class="v">${stats ? stats.ppl : "—"}</div></div>
    <div class="kpi"><div class="k">Throughput (L4)</div><div class="v">${stats ? stats.tps : "—"}</div></div>
    <div class="kpi"><div class="k">Stream G1+G2 Energy</div><div class="v">${hs ? ((hs.grade_energy[1]+hs.grade_energy[2])*100).toFixed(1)+"%" : "—"}</div></div>
    <div class="kpi"><div class="k">Head Comm Ratio</div><div class="v">${hs ? hs.commutator_ratio.toFixed(3) : "—"}</div></div>
  `;

  const aRows = ANALOGIES.map(([a,b,c,d,lbl]) => {
    const cs = (a in idx && b in idx && c in idx && d in idx)
      ? cos3(sub3(raw[idx[a]], raw[idx[b]]), sub3(raw[idx[c]], raw[idx[d]])) : null;
    return `<tr><td><code>${a}-${b}</code> ≈ <code>${c}-${d}</code></td><td>${lbl}</td><td><b>${cs !== null ? cs.toFixed(3) : "—"}</b></td></tr>`;
  }).join("");
  document.getElementById("analogyBox").innerHTML = `<table><thead><tr><th>3D Vector Analogy</th><th>Type</th><th>Cos</th></tr></thead><tbody>${aRows}</tbody></table>`;

  const pRows = Object.entries(sub.groups).map(([g, vals]) => {
    const [g0,g1,g2,g3] = vals.grade_energy;
    return `<tr><td><span class="dot" style="background:${COLORS[g]||'#888'}"></span><code>${g}</code></td><td>${((g1+g2)*100).toFixed(1)}%</td><td>${(vals.even_fraction*100).toFixed(1)}%</td><td><div class="bar-wrap"><div class="g0" style="width:${g0*100}%"></div><div class="g1" style="width:${g1*100}%"></div><div class="g2" style="width:${g2*100}%"></div><div class="g3" style="width:${g3*100}%"></div></div></td></tr>`;
  }).join("");
  document.getElementById("posTable").innerHTML = `<table><thead><tr><th>POS Group</th><th>G1+G2</th><th>Even</th><th>G0 / G1 / G2 / G3</th></tr></thead><tbody>${pRows}</tbody></table>`;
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

[armSel, streamSel, subspaceSel, headSel, subsetSel].forEach(el => {
  el.addEventListener("change", () => {
    if (el === armSel) refreshStreams();
    else if (el === streamSel || el === subspaceSel) refreshHeads();
    else render();
  });
});

fillSelect(armSel, Object.keys(DATA.probes).map(a => {
  const s = DATA.summary[a];
  return [a, s ? `${a} (PPL ${s.ppl})` : a];
}), false);
if ([...armSel.options].some(o => o.value === "dense-geoglu")) armSel.value = "dense-geoglu";
refreshStreams();
if ([...streamSel.options].some(o => o.value === "L1.u_static")) {
  streamSel.value = "L1.u_static";
  refreshHeads();
}
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build interactive 3D HTML viewer for TinyStories probes")
    parser.add_argument("--root", type=Path, default=Path("results/phase2_tinystories"))
    parser.add_argument("--out", type=Path, default=Path("results/phase2_tinystories/viz_tinystories_3d.html"))
    args = parser.parse_args()

    probes = json.loads((args.root / "linguistic_probes.json").read_text())
    rows = [json.loads(line) for line in (args.root / "runs.jsonl").read_text().splitlines() if line.strip()]
    by_arm: dict[str, list[dict]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)

    summary = {}
    for arm, rs in by_arm.items():
        ppls = [r["best_val_ppl"] for r in rs]
        tps = sum(r["toks_per_sec"] for r in rs) / len(rs)
        mean_ppl = sum(ppls) / len(ppls)
        summary[arm] = {"ppl": f"{mean_ppl:.2f}", "tps": f"{tps:,.0f} tok/s"}

    payload = {"probes": probes, "summary": summary}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(payload)))
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
