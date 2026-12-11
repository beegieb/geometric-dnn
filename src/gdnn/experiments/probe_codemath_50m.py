"""Deep Code, Math, State-Tracking, and Token-Gate (sta-tok-swiglu) probes for Phase 5B 50M checkpoints."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from ..algebra import pick_device
from ..gpt import CliffordGPT
from ..probes import grade_energy, spacetime_metrics
from .deep_probe_50m import effective_rank, eval_induction_copy_acc
from .eval_gpt import load_gpt_checkpoint, probe_head_circuit_atlas

ARMS = (
    "std-swiglu",
    "diag-swiglu",
    "diag-tok-swiglu",
    "sta-swiglu",
    "sta-tok-swiglu",
    "hybrid-swiglu",
    "hybrid-tok-swiglu",
    "headsplit-tok-swiglu",
)

# Forced-choice (prompt, correct_single_tok, wrong_single_tok) probes across Python & Math.
CODE_MATH_PROBES: dict[str, list[tuple[str, str, str]]] = {
    "python_var_tracking": [
        ("x = 10\ny = 20\n# value of x is\nassert x ==", " 10", " 20"),
        ("x = 10\ny = 20\n# value of y is\nassert y ==", " 20", " 10"),
        ("a = 5\nb = 8\na = b\nassert a ==", " 8", " 5"),
        ("first = 'cat'\nsecond = 'dog'\nfirst, second = second, first\nassert first == '", "dog", "cat"),
        ("first = 'cat'\nsecond = 'dog'\nfirst, second = second, first\nassert second == '", "cat", "dog"),
        ("data = {'apple': 3, 'banana': 7}\nval = data['banana']\nassert val ==", " 7", " 3"),
        ("data = {'apple': 3, 'banana': 7}\nval = data['apple']\nassert val ==", " 3", " 7"),
        ("count = 1\ncount = count + 1\nassert count ==", " 2", " 1"),
        ("items = [10, 20, 30]\nfirst = items[0]\nassert first ==", " 10", " 30"),
        ("flag = True\nflag = not flag\nassert flag is", " False", " True"),
    ],
    "python_syntax_logic": [
        ("def add(a, b):\n    return a +", " b", " c"),
        ("def square(n):\n    return n *", " n", " 2"),
        ("for idx in range(len(items)):\n    print(items[", "idx", "len"),
        ("class Point:\n    def __init__(self, x, y):\n        self.x =", " x", " y"),
        ("class Point:\n    def __init__(self, x, y):\n        self.x = x\n        self.y =", " y", " x"),
        ("if x > 0:\n    sign = 'positive'\nelse:\n    sign = '", "negative", "positive"),
        ("def is_even(n):\n    return n % 2 ==", " 0", " 1"),
        ("import numpy as np\narr = np.zeros((3, 3))\nassert arr.shape == (", "3", "9"),
    ],
    "math_arithmetic_algebra": [
        ("Calculate: 2 + 3 =", " 5", " 6"),
        ("Calculate: 4 + 5 =", " 9", " 8"),
        ("Calculate: 10 - 3 =", " 7", " 6"),
        ("Calculate: 3 * 4 =", " 12", " 7"),
        ("Calculate: 6 * 7 =", " 42", " 36"),
        ("Solve for x: x + 3 = 7. Therefore x =", " 4", " 10"),
        ("Solve for x: 2x = 10. Therefore x =", " 5", " 8"),
        ("Solve for x: 3x = 12. Therefore x =", " 4", " 9"),
        ("The derivative of x^2 with respect to x is 2", "x", "2"),
        ("The derivative of sin(x) is", " cos", " sin"),
        ("Since a = b and b = c, by transitivity a =", " c", " b"),
        ("The area of a rectangle with width w and height h is w *", " h", " w"),
    ],
}

DOMAIN_SNIPPETS: dict[str, str] = {
    "code": (
        "def binary_search(arr, target):\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
        "        elif arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n"
    ),
    "math": (
        "Theorem: For any real numbers a and b, (a + b)^2 = a^2 + 2ab + b^2. "
        "Proof: By the distributive property of multiplication over addition, "
        "(a + b)(a + b) = a(a + b) + b(a + b) = a^2 + ab + ba + b^2. "
        "Because multiplication of real numbers is commutative, ab = ba, so the sum equals a^2 + 2ab + b^2. "
        "In contrast, for 4x4 matrices A and B, (A + B)^2 = A^2 + AB + BA + B^2 where AB != BA in general."
    ),
    "prose": (
        "In physics, special relativity describes the relationship between space and time for objects moving at constant velocities. "
        "Albert Einstein proposed that the laws of physics are identical in all inertial frames and the speed of light in a vacuum "
        "is the same for all observers regardless of the motion of the light source."
    ),
}


@torch.no_grad()
def eval_probes(model: CliffordGPT, enc, device: torch.device) -> dict[str, dict[str, float]]:
    out = {}
    for cat, items in CODE_MATH_PROBES.items():
        correct = 0
        margins = []
        for prompt, good, bad in items:
            ids = enc.encode(prompt)
            g_id = enc.encode(good)[0]
            b_id = enc.encode(bad)[0]
            logits, _ = model(torch.tensor([ids], dtype=torch.long, device=device))
            lp = F.log_softmax(logits[0, -1].float(), dim=-1)
            margin = float((lp[g_id] - lp[b_id]).item())
            margins.append(margin)
            correct += int(margin > 0.0)
        out[cat] = {"acc": round(correct / len(items), 4), "mean_margin": round(float(np.mean(margins)), 4)}
    return out


@torch.no_grad()
def probe_domain_grades_and_tok_gates(model: CliffordGPT, enc, device: torch.device) -> dict:
    is_m4 = model.cfg.attn_mode.startswith("geo") or model.cfg.attn_mode.startswith("hybrid")
    is_headsplit = model.cfg.attn_mode.startswith("headsplit")
    split_m = (model.cfg.n_heads // 2) * ((model.cfg.d_model // model.cfg.n_heads) // 16)
    out = {}
    for dom, text in DOMAIN_SNIPPETS.items():
        ids = enc.encode(text)
        toks = [enc.decode([i]) for i in ids]
        x = torch.tensor([ids], dtype=torch.long, device=device)
        _, _, inters = model(x, return_intermediates=True)

        g0_by_layer = []
        g0_diag_by_layer = []
        g0_sta_by_layer = []
        boost_by_layer = []
        tok_gate_by_layer = []
        tok_gate_diag_by_layer = []
        tok_gate_sta_by_layer = []
        for li, inter in enumerate(inters):
            if is_headsplit:
                # First half of heads are 1D diag (native q_m4 coords); second half are Cl(3,1) (q_blade)!
                q_diag = inter["attn"]["q_m4"][0, :, :split_m, :].float().reshape(-1, 16)
                q_sta = inter["attn"]["q_blade"][0, :, split_m:, :].float().reshape(-1, 16)
                ge_d = grade_energy(q_diag, 4).mean(dim=0).cpu().tolist()
                ge_s = grade_energy(q_sta, 4).mean(dim=0).cpu().tolist()
                g0_diag_by_layer.append(round(ge_d[0], 4))
                g0_sta_by_layer.append(round(ge_s[0], 4))
                g0_by_layer.append(round(ge_s[0], 4))
                st = spacetime_metrics(q_sta, 3, 1)
                boost_by_layer.append(round(st["boost_bivector_frac"], 4))
            else:
                q = inter["attn"]["q_blade" if is_m4 else "q_m4"][0].float().reshape(-1, 16)
                ge = grade_energy(q, 4).mean(dim=0).cpu().tolist()
                st = spacetime_metrics(q, 3, 1)
                g0_by_layer.append(round(ge[0], 4))
                boost_by_layer.append(round(st["boost_bivector_frac"], 4))
            if "gate" in inter["attn"]:
                g_t = inter["attn"]["gate"]
                if g_t.ndim == 3 and g_t.shape[1] == len(ids):
                    # Token-conditioned 2-way gate (1, T, M) -> mean across M per token
                    tok_gate_by_layer.append(g_t[0].float().mean(dim=-1).cpu().tolist())
                    if is_headsplit:
                        tok_gate_diag_by_layer.append(g_t[0, :, :split_m].float().mean(dim=-1).cpu().tolist())
                        tok_gate_sta_by_layer.append(g_t[0, :, split_m:].float().mean(dim=-1).cpu().tolist())
                elif g_t.ndim == 4 and g_t.shape[1] == len(ids) and g_t.shape[-1] == 3:
                    # Token-conditioned 3-way simplex (1, T, M, 3) -> track w_sta (index 2)
                    tok_gate_by_layer.append(g_t[0, ..., 2].float().mean(dim=-1).cpu().tolist())

        dom_entry: dict = {
            "g0_by_layer": g0_by_layer,
            "boost_by_layer": boost_by_layer,
            "mean_g0": round(float(np.mean(g0_by_layer)), 4),
        }
        if is_headsplit:
            dom_entry["g0_diag_heads_by_layer"] = g0_diag_by_layer
            dom_entry["g0_sta_heads_by_layer"] = g0_sta_by_layer
            dom_entry["mean_g0_diag_heads"] = round(float(np.mean(g0_diag_by_layer)), 4)
            dom_entry["mean_g0_sta_heads"] = round(float(np.mean(g0_sta_by_layer)), 4)
        if tok_gate_by_layer:
            # Average token gate across mid/late layers (L4..L7) to see which tokens trigger Copy vs. Compose!
            arr = np.asarray(tok_gate_by_layer)  # (L, T)
            dom_entry["tok_gate_layer_means"] = [round(float(v), 4) for v in arr.mean(axis=1)]
            dom_entry["tok_gate_layer_stds"] = [round(float(v), 4) for v in arr.std(axis=1)]
            if is_headsplit and tok_gate_diag_by_layer:
                arr_d = np.asarray(tok_gate_diag_by_layer)
                arr_s = np.asarray(tok_gate_sta_by_layer)
                dom_entry["tok_gate_diag_layer_means"] = [round(float(v), 4) for v in arr_d.mean(axis=1)]
                dom_entry["tok_gate_sta_layer_means"] = [round(float(v), 4) for v in arr_s.mean(axis=1)]
            late_tok_g = arr[4:].mean(axis=0)  # (T,)
            pairs = sorted([(round(float(g), 4), toks[i], i) for i, g in enumerate(late_tok_g)])
            dom_entry["lowest_gate_tokens_L4_7"] = pairs[:8]
            dom_entry["highest_gate_tokens_L4_7"] = pairs[-8:][::-1]
        out[dom] = dom_entry
    return out


def main() -> None:
    device = torch.device(pick_device())
    enc = tiktoken.get_encoding("gpt2")
    models_root = Path("results/phase5b_codemath_50m/models")
    out_dir = Path("results/phase5b_codemath_50m/probes")
    out_dir.mkdir(parents=True, exist_ok=True)

    runs_map = {}
    runs_jsonl = Path("results/phase5b_codemath_50m/runs.jsonl")
    if runs_jsonl.exists():
        for line in runs_jsonl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                runs_map[r["arm"]] = r

    results = {}
    for arm in ARMS:
        p = models_root / f"50m_{arm}_s1" / "best.pt"
        if not p.exists():
            print(f"Skipping {arm} (missing {p})", flush=True)
            continue
        print(f"=== Probing Phase 5B {arm} on {device} ===", flush=True)
        model, ckpt = load_gpt_checkpoint(p, device)
        ind_copy = eval_induction_copy_acc(model, device)
        atlas = probe_head_circuit_atlas(model, device)
        cm_probes = eval_probes(model, enc, device)
        dom_geo = probe_domain_grades_and_tok_gates(model, enc, device)

        # Final-layer effective rank on combined domain snippets
        all_ids = [enc.encode(t)[:96] for t in DOMAIN_SNIPPETS.values()]
        min_l = min(len(a) for a in all_ids)
        batch = torch.tensor([a[:min_l] for a in all_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            x = model.tok_emb(batch)
            cos, sin = model.rope_cos[:, :, :min_l, :], model.rope_sin[:, :, :min_l, :]
            for blk in model.blocks:
                x = blk(x, cos, sin)
            rank7 = round(effective_rank(x.reshape(-1, model.cfg.d_model).cpu()), 2)

        results[arm] = {
            "arm": arm,
            "run": runs_map.get(arm),
            "induction_copy": ind_copy,
            "corr_gate_induction": atlas["corr_gate_induction"],
            "max_induction": atlas["max_induction"],
            "top_induction_heads": atlas["top_induction_heads"],
            "code_math_probes": cm_probes,
            "domain_geometry": dom_geo,
            "rank_L7": rank7,
        }
        print(
            f"  ind_copy={ind_copy['acc']:.3f} | corr(g,ind)={atlas['corr_gate_induction']} | "
            f"py_var={cm_probes['python_var_tracking']['acc']:.2f} ({cm_probes['python_var_tracking']['mean_margin']:+.2f}) | "
            f"py_syn={cm_probes['python_syntax_logic']['acc']:.2f} ({cm_probes['python_syntax_logic']['mean_margin']:+.2f}) | "
            f"math={cm_probes['math_arithmetic_algebra']['acc']:.2f} ({cm_probes['math_arithmetic_algebra']['mean_margin']:+.2f}) | "
            f"rank7={rank7:.1f}",
            flush=True,
        )

    (out_dir / "codemath_probes.json").write_text(json.dumps(results, indent=2) + "\n")

    md = ["# Phase 5B: Code + Math + Prose 50M Deep Probe Summary", ""]
    md += [
        "## 1. Domain Val Loss & Targeted Behavioral Probes",
        "| Arm | Val Mix | Val Code | Val Math | Val Prose | Induction Copy | Py Var Track | Py Syntax | Math Alg | Corr(g_h, Ind) | L7 Rank |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        if arm not in results:
            continue
        r = results[arm]
        run = r["run"] or {}
        dom = run.get("best_domain_val_loss") or {}
        cm = r["code_math_probes"]
        md.append(
            f"| `{arm}` | {run.get('best_val_loss', float('nan')):.4f} | {dom.get('code', float('nan')):.4f} | "
            f"{dom.get('math', float('nan')):.4f} | {dom.get('prose', float('nan')):.4f} | "
            f"**{r['induction_copy']['acc']:.3f}** | "
            f"{cm['python_var_tracking']['acc']:.2f} ({cm['python_var_tracking']['mean_margin']:+.2f}) | "
            f"{cm['python_syntax_logic']['acc']:.2f} ({cm['python_syntax_logic']['mean_margin']:+.2f}) | "
            f"{cm['math_arithmetic_algebra']['acc']:.2f} ({cm['math_arithmetic_algebra']['mean_margin']:+.2f}) | "
            f"{r['corr_gate_induction']} | {r['rank_L7']:.1f} |"
        )

    md += [
        "",
        "## 2. Query Grade-0 Identity Concentration by Domain (`L0 -> L7`)",
        "| Arm | Domain | Mean G0 | L0..L7 |",
        "| :--- | :--- | ---: | :--- |",
    ]
    for arm in (
        "headsplit-tok-swiglu",
        "sta-swiglu",
        "sta-tok-swiglu",
        "hybrid-swiglu",
        "hybrid-tok-swiglu",
        "diag-swiglu",
        "diag-tok-swiglu",
        "std-swiglu",
    ):
        if arm not in results:
            continue
        for dom in ("code", "math", "prose"):
            dg = results[arm]["domain_geometry"][dom]
            arr_str = ", ".join(f"{v:.2f}" for v in dg["g0_by_layer"])
            md.append(f"| `{arm}` | `{dom}` | {dg['mean_g0']:.3f} | `[{arr_str}]` |")

    if "headsplit-tok-swiglu" in results:
        md += [
            "",
            "## 4. Disjoint Head-Split Geometry Check (`headsplit-tok-swiglu`: H0–H3 Diag vs. H4–H7 Cl(3,1))",
            "| Domain | Diag Heads `G0` (H0–H3) | Cl(3,1) Heads `G0` (H4–H7) | Diag L0..L7 | Cl(3,1) L0..L7 |",
            "| :--- | ---: | ---: | :--- | :--- |",
        ]
        for dom in ("code", "math", "prose"):
            dg = results["headsplit-tok-swiglu"]["domain_geometry"][dom]
            d_str = ", ".join(f"{v:.2f}" for v in dg["g0_diag_heads_by_layer"])
            s_str = ", ".join(f"{v:.2f}" for v in dg["g0_sta_heads_by_layer"])
            md.append(
                f"| `{dom}` | {dg['mean_g0_diag_heads']:.3f} | **{dg['mean_g0_sta_heads']:.3f}** | `[{d_str}]` | `[{s_str}]` |"
            )

    if "sta-tok-swiglu" in results:
        md += ["", "## 3. Token-Conditioned Gate `g_h(x_t)` Inspection (`sta-tok-swiglu`, L4–L7)"]
        for dom in ("code", "math", "prose"):
            dg = results["sta-tok-swiglu"]["domain_geometry"][dom]
            low = ", ".join(f"`{t!r}`({g:.3f})" for g, t, _ in dg["lowest_gate_tokens_L4_7"][:6])
            high = ", ".join(f"`{t!r}`({g:.3f})" for g, t, _ in dg["highest_gate_tokens_L4_7"][:6])
            md.append(f"- **`{dom}`** layer mean `g(x)`: `{dg['tok_gate_layer_means']}` (std `{dg['tok_gate_layer_stds']}`)")
            md.append(f"  - Lowest `g(x)` (Copy-leaning): {low}")
            md.append(f"  - Highest `g(x)` (Clifford Compose-leaning): {high}")

    (out_dir / "summary.md").write_text("\n".join(md) + "\n")
    print(f"Wrote {out_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
