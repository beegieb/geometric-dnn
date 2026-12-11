"""Phase 6 (124M x 2.5B) unified report merger and deep reasoning / spacetime geometry probe suite.

Merges per-arm runs in ``results/phase6_codemath_124m/{arm}/runs.jsonl`` into a unified
``results/phase6_codemath_124m/report.md``, then runs on all three 124M x 2.5B checkpoints
(``std-swiglu``, ``diag-tok-swiglu``, ``sta-tok-swiglu``):
  1. HellaSwag zero-shot validation (2,000 examples, ``acc`` & ``acc_norm``)
  2. 60 targeted forced-choice probes across 5 categories:
     - Python multi-step variable tracking (15)
     - Python syntax & logic (12)
     - Math arithmetic & algebra (15)
     - Non-commutative / order-dependent state tracking (10)
     - Multi-hop prose entity state tracking (8)
  3. Exact in-context induction copying & 144-head (12x12) circuit atlas
  4. 12-layer (L0..L11) domain-stratified G0 scalar identity & token gate g(x_t) analysis
  5. Final-layer (L11) effective rank, cross-model Linear CKA, and live generation samples
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from ..algebra import pick_device
from ..gpt import CliffordGPT
from ..probes import grade_energy, spacetime_metrics
from .deep_probe_50m import effective_rank, eval_induction_copy_acc, linear_cka
from .eval_gpt import ensure_hellaswag, eval_hellaswag, load_gpt_checkpoint, probe_head_circuit_atlas
from .fineweb_gpt import write_report
from .probe_codemath_50m import DOMAIN_SNIPPETS

ARMS = ("std-swiglu", "diag-tok-swiglu", "sta-tok-swiglu")

PROBES_124M: dict[str, list[tuple[str, str, str]]] = {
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
        ("items = [10, 20, 30]\nlast = items[-1]\nassert last ==", " 30", " 10"),
        ("flag = True\nflag = not flag\nassert flag is", " False", " True"),
        ("p = 4\nq = p\np = 9\nassert q ==", " 4", " 9"),
        ("cfg = {'lr': 1, 'wd': 5}\ncfg['lr'] = 3\nassert cfg['lr'] ==", " 3", " 1"),
        ("a, b, c = 1, 2, 3\nb = a + c\nassert b ==", " 4", " 2"),
        ("x = 'red'\ny = 'blue'\nz = x\nx = y\nassert z == '", "red", "blue"),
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
        ("squares = [x * x for x in range(5)]\nassert len(squares) ==", " 5", " 4"),
        ("try:\n    res = 1 / 0\nexcept", " ZeroDivisionError", " KeyError"),
        ("with open('data.txt', 'r') as f:\n    text = f.", "read", "write"),
        ("def factorial(n):\n    if n <= 1:\n        return", " 1", " 0"),
    ],
    "math_arithmetic_algebra": [
        ("Calculate: 2 + 3 =", " 5", " 6"),
        ("Calculate: 4 + 5 =", " 9", " 8"),
        ("Calculate: 10 - 3 =", " 7", " 6"),
        ("Calculate: 3 * 4 =", " 12", " 7"),
        ("Calculate: 6 * 7 =", " 42", " 36"),
        ("Calculate: 15 + 27 =", " 42", " 32"),
        ("Calculate: 100 / 4 =", " 25", " 20"),
        ("Solve for x: x + 3 = 7. Therefore x =", " 4", " 10"),
        ("Solve for x: 2x = 10. Therefore x =", " 5", " 8"),
        ("Solve for x: 3x = 12. Therefore x =", " 4", " 9"),
        ("Solve for x: 2x + 1 = 9. Therefore x =", " 4", " 5"),
        ("The derivative of x^2 with respect to x is 2", "x", "2"),
        ("The derivative of sin(x) is", " cos", " sin"),
        ("Since a = b and b = c, by transitivity a =", " c", " b"),
        ("The area of a rectangle with width w and height h is w *", " h", " w"),
    ],
    "noncomm_order_reasoning": [
        # Order-dependent affine operations: (2 * 3) + 1 = 7 vs (2 + 1) * 3 = 9
        ("x = 2\nx = x * 3\nx = x + 1\nassert x ==", " 7", " 9"),
        ("x = 2\nx = x + 1\nx = x * 3\nassert x ==", " 9", " 7"),
        ("x = 10\nx = x - 4\nx = x * 2\nassert x ==", " 12", " 2"),
        ("x = 10\nx = x * 2\nx = x - 4\nassert x ==", " 16", " 12"),
        # Stack LIFO order
        ("stack = []\nstack.append(1)\nstack.append(2)\ntop = stack.pop()\nassert top ==", " 2", " 1"),
        ("stack = ['a', 'b']\nstack.append('c')\nlast = stack.pop()\nassert last == '", "c", "a"),
        # Sequential overwrite order
        ("state = 'open'\nstate = 'closed'\nstate = 'locked'\nassert state == '", "locked", "closed"),
        ("state = 'locked'\nstate = 'closed'\nstate = 'open'\nassert state == '", "open", "locked"),
        # 3-cycle permutation
        ("a, b, c = 1, 2, 3\na, b, c = b, c, a\nassert a ==", " 2", " 3"),
        ("a, b, c = 1, 2, 3\na, b, c = c, a, b\nassert a ==", " 3", " 2"),
    ],
    "multi_hop_entity_tracking": [
        ("Alice gave the brass key to Bob. Bob put the key inside the green box. The brass key is now in the", " green", " red"),
        ("Maya placed the notebook on the desk. Later, Sam moved the notebook to the shelf. The notebook is now on the", " shelf", " desk"),
        ("The red ball is in Box A. The blue ball is in Box B. We swap the contents of Box A and Box B. Now Box A contains the", " blue", " red"),
        ("The red ball is in Box A. The blue ball is in Box B. We swap the contents of Box A and Box B. Now Box B contains the", " red", " blue"),
        ("In a race, Liam finished ahead of Noah, and Emma finished ahead of Liam. The winner of the race was", " Emma", " Noah"),
        ("Paris is in France. Marie lives in Paris. Therefore Marie lives in", " France", " Spain"),
        ("Every mammal is warm-blooded. A dolphin is a mammal. Therefore a dolphin is", " warm", " cold"),
        ("First, turn left at the library. Next, turn right at the bridge. The second turn is at the", " bridge", " library"),
    ],
}

GEN_PROMPTS: dict[str, str] = {
    "code": "def merge_sorted(a, b):\n    \"\"\"Merge two sorted lists into one sorted list.\"\"\"\n",
    "math": "Theorem: The sum of the first n positive integers is n(n + 1) / 2.\nProof by induction:\n",
    "prose": "In modern physics, spacetime combines three spatial dimensions and one time dimension into",
}


def merge_phase6_reports(root: Path) -> list[dict]:
    rows: list[dict] = []
    for arm in ARMS:
        p = root / arm / "runs.jsonl"
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    if rows:
        (root / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        write_report(root, rows)
        print(f"Merged {len(rows)} arms -> {root / 'report.md'}", flush=True)
    return rows


@torch.no_grad()
def eval_probes_124m(model: CliffordGPT, enc, device: torch.device) -> dict[str, dict[str, float]]:
    out = {}
    for cat, items in PROBES_124M.items():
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
        out[cat] = {
            "acc": round(correct / len(items), 4),
            "correct": correct,
            "total": len(items),
            "mean_margin": round(float(np.mean(margins)), 4),
        }
    return out


@torch.no_grad()
def probe_12l_geometry_and_gates(model: CliffordGPT, enc, device: torch.device) -> dict:
    is_m4 = model.cfg.attn_mode.startswith("geo") or model.cfg.attn_mode.startswith("hybrid")
    out = {}
    for dom, text in DOMAIN_SNIPPETS.items():
        ids = enc.encode(text)
        toks = [enc.decode([i]) for i in ids]
        x = torch.tensor([ids], dtype=torch.long, device=device)
        _, _, inters = model(x, return_intermediates=True)

        g0_by_layer = []
        boost_by_layer = []
        tok_gate_by_layer = []
        for inter in inters:
            q = inter["attn"]["q_blade" if is_m4 else "q_m4"][0].float().reshape(-1, 16)
            ge = grade_energy(q, 4).mean(dim=0).cpu().tolist()
            st = spacetime_metrics(q, 3, 1)
            g0_by_layer.append(round(ge[0], 4))
            boost_by_layer.append(round(st["boost_bivector_frac"], 4))
            if "gate" in inter["attn"]:
                g_t = inter["attn"]["gate"]
                if g_t.ndim == 3 and g_t.shape[1] == len(ids):
                    tok_gate_by_layer.append(g_t[0].float().mean(dim=-1).cpu().tolist())

        entry: dict = {
            "g0_by_layer": g0_by_layer,
            "boost_by_layer": boost_by_layer,
            "mean_g0": round(float(np.mean(g0_by_layer)), 4),
        }
        if tok_gate_by_layer:
            arr = np.asarray(tok_gate_by_layer)  # (12, T)
            entry["tok_gate_layer_means"] = [round(float(v), 4) for v in arr.mean(axis=1)]
            entry["tok_gate_layer_stds"] = [round(float(v), 4) for v in arr.std(axis=1)]
            half = arr.shape[0] // 2  # L6..L11
            late_tok_g = arr[half:].mean(axis=0)
            pairs = sorted([(round(float(g), 4), toks[i], i) for i, g in enumerate(late_tok_g)])
            entry["lowest_gate_tokens_L6_11"] = pairs[:8]
            entry["highest_gate_tokens_L6_11"] = pairs[-8:][::-1]
        out[dom] = entry
    return out


@torch.no_grad()
def sample_generations(model: CliffordGPT, enc, device: torch.device) -> dict[str, str]:
    gens = {}
    for k, prompt in GEN_PROMPTS.items():
        ids = enc.encode(prompt)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        torch.manual_seed(42)
        out_ids = model.generate(x, max_new_tokens=64, temperature=0.7, top_k=40)[0].tolist()
        gens[k] = enc.decode(out_ids[len(ids) :])
    return gens


def main() -> None:
    root = Path("results/phase6_codemath_124m")
    out_dir = root / "probes"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = merge_phase6_reports(root)
    runs_map = {r["arm"]: r for r in rows}

    device = torch.device(pick_device())
    enc = tiktoken.get_encoding("gpt2")
    hs_path = ensure_hellaswag(Path("data/eval_cache"), need_rows=2000)

    # Shared snippet batch for L11 rank and cross-model Linear CKA
    all_ids = [enc.encode(t)[:96] for t in DOMAIN_SNIPPETS.values()]
    min_l = min(len(a) for a in all_ids)
    shared_batch = torch.tensor([a[:min_l] for a in all_ids], dtype=torch.long, device=device)

    results: dict[str, dict] = {}
    final_reps: dict[str, torch.Tensor] = {}

    for arm in ARMS:
        ckpt_path = root / arm / "models" / f"124m_{arm}_s1" / "best.pt"
        if not ckpt_path.exists():
            print(f"Skipping {arm} (missing {ckpt_path})", flush=True)
            continue
        print(f"\n=== Probing Phase 6 124M {arm} on {device} ===", flush=True)
        model, _ = load_gpt_checkpoint(ckpt_path, device)

        hs = eval_hellaswag(model, enc, hs_path, device, limit=2000)
        print(f"  HellaSwag (2k): acc={hs['acc']:.4f} | acc_norm={hs['acc_norm']:.4f}", flush=True)

        ind_copy = eval_induction_copy_acc(model, device)
        atlas = probe_head_circuit_atlas(model, device)
        probes = eval_probes_124m(model, enc, device)
        dom_geo = probe_12l_geometry_and_gates(model, enc, device)
        gens = sample_generations(model, enc, device)

        with torch.no_grad():
            x = model.tok_emb(shared_batch)
            cos, sin = model.rope_cos[:, :, :min_l, :], model.rope_sin[:, :, :min_l, :]
            for blk in model.blocks:
                x = blk(x, cos, sin)
            rep = x.reshape(-1, model.cfg.d_model).float().cpu()
            final_reps[arm] = rep
            rank11 = round(effective_rank(rep), 2)

        total_correct = sum(v["correct"] for v in probes.values())
        total_items = sum(v["total"] for v in probes.values())
        results[arm] = {
            "arm": arm,
            "run": runs_map.get(arm),
            "hellaswag_2k": hs,
            "induction_copy": ind_copy,
            "corr_gate_induction": atlas["corr_gate_induction"],
            "max_induction": atlas["max_induction"],
            "top_induction_heads": atlas["top_induction_heads"],
            "probes": probes,
            "probes_overall_acc": round(total_correct / total_items, 4),
            "domain_geometry": dom_geo,
            "rank_L11": rank11,
            "generations": gens,
        }
        print(
            f"  ind_copy={ind_copy['acc']:.3f} | corr(g,ind)={atlas['corr_gate_induction']} | "
            f"60-probe overall={total_correct}/{total_items} ({total_correct / total_items:.1%}) | "
            f"var={probes['python_var_tracking']['acc']:.0%} syn={probes['python_syntax_logic']['acc']:.0%} "
            f"math={probes['math_arithmetic_algebra']['acc']:.0%} noncomm={probes['noncomm_order_reasoning']['acc']:.0%} "
            f"hop={probes['multi_hop_entity_tracking']['acc']:.0%} | rank11={rank11:.1f}",
            flush=True,
        )
        del model
        if device.type == "mps":
            torch.mps.empty_cache()

    cka_matrix: dict[str, dict[str, float]] = {}
    present_arms = [a for a in ARMS if a in final_reps]
    for a in present_arms:
        cka_matrix[a] = {}
        for b in present_arms:
            cka_matrix[a][b] = round(linear_cka(final_reps[a], final_reps[b]), 4)

    payload = {"arms": results, "linear_cka_L11": cka_matrix}
    (out_dir / "probes_124m.json").write_text(json.dumps(payload, indent=2) + "\n")

    md = ["# Phase 6: 124M GPT-2 Small (2.5B Tokens) Deep Reasoning & Geometry Summary", ""]
    md += [
        "## 1. Validation Loss, HellaSwag (2K), Induction & Effective Rank",
        "| Arm (124M × 2.5B) | Val Mix (PPL) | Val Prose | Val Code | Val Math | HellaSwag `acc_norm` | Induction Copy | Corr(g_h, Ind) | L11 Rank |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in present_arms:
        r = results[arm]
        run = r["run"] or {}
        dom = run.get("best_domain_val_loss") or {}
        md.append(
            f"| `{arm}` | **{run.get('best_val_loss', float('nan')):.4f}** ({run.get('best_val_ppl', float('nan')):.2f}) | "
            f"{dom.get('prose', float('nan')):.4f} | {dom.get('code', float('nan')):.4f} | {dom.get('math', float('nan')):.4f} | "
            f"**{r['hellaswag_2k']['acc_norm']:.1%}** ({r['hellaswag_2k']['acc']:.1%}) | "
            f"**{r['induction_copy']['acc']:.1%}** | {r['corr_gate_induction']} | {r['rank_L11']:.1f} |"
        )

    md += [
        "",
        "## 2. Targeted 60-Item Code, Math & Reasoning Suite (Acc & Mean Logit Margin)",
        "| Arm | Overall (60) | Py Var Track (15) | Py Syntax (12) | Math Alg (15) | Non-Comm Order (10) | Multi-Hop Entity (8) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in present_arms:
        r = results[arm]
        p = r["probes"]
        md.append(
            f"| `{arm}` | **{r['probes_overall_acc']:.1%}** | "
            f"{p['python_var_tracking']['acc']:.0%} ({p['python_var_tracking']['mean_margin']:+.2f}) | "
            f"{p['python_syntax_logic']['acc']:.0%} ({p['python_syntax_logic']['mean_margin']:+.2f}) | "
            f"{p['math_arithmetic_algebra']['acc']:.0%} ({p['math_arithmetic_algebra']['mean_margin']:+.2f}) | "
            f"{p['noncomm_order_reasoning']['acc']:.0%} ({p['noncomm_order_reasoning']['mean_margin']:+.2f}) | "
            f"{p['multi_hop_entity_tracking']['acc']:.0%} ({p['multi_hop_entity_tracking']['mean_margin']:+.2f}) |"
        )

    md += [
        "",
        "## 3. 12-Layer Query Grade-0 Scalar Identity Concentration (`L0 -> L11`)",
        "| Arm | Domain | Mean `G0` | `L0..L11` |",
        "| :--- | :--- | ---: | :--- |",
    ]
    for arm in present_arms:
        for dom in ("code", "math", "prose"):
            dg = results[arm]["domain_geometry"][dom]
            arr_str = ", ".join(f"{v:.2f}" for v in dg["g0_by_layer"])
            md.append(f"| `{arm}` | `{dom}` | **{dg['mean_g0']:.3f}** | `[{arr_str}]` |")

    if "sta-tok-swiglu" in results:
        md += ["", "## 4. Token-Conditioned Gate `g_h(x_t)` Switching (`sta-tok-swiglu`, L6–L11)"]
        for dom in ("code", "math", "prose"):
            dg = results["sta-tok-swiglu"]["domain_geometry"][dom]
            low = ", ".join(f"`{t!r}`({g:.3f})" for g, t, _ in dg["lowest_gate_tokens_L6_11"][:6])
            high = ", ".join(f"`{t!r}`({g:.3f})" for g, t, _ in dg["highest_gate_tokens_L6_11"][:6])
            md.append(f"- **`{dom}`** layer mean `g(x)`: `{dg['tok_gate_layer_means']}`")
            md.append(f"  - Lowest `g(x)` (Copy-leaning): {low}")
            md.append(f"  - Highest `g(x)` (Clifford Compose-leaning): {high}")

    md += ["", "## 5. Final-Layer (`L11`) Cross-Model Linear CKA"]
    hdr = "| Arm | " + " | ".join(f"`{a}`" for a in present_arms) + " |"
    sep = "| :--- | " + " | ".join("---:" for _ in present_arms) + " |"
    md += [hdr, sep]
    for a in present_arms:
        md.append(f"| `{a}` | " + " | ".join(f"{cka_matrix[a][b]:.4f}" for b in present_arms) + " |")

    (out_dir / "summary.md").write_text("\n".join(md) + "\n")
    print(f"\nWrote {out_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
