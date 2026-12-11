"""Phase 6 Deep 124M Causal Stage-Surgery & 12-Layer Spacetime Geometry Probes.

Tests the 3-stage 12-layer circuit discovered in 124M ``sta-tok-swiglu`` against
``diag-tok-swiglu`` and ``std-swiglu`` via causal gate interventions:
  - Stage 1 (L0..L4): Near-identity Lie perturbations (G0 = 65-82%, g ~ 0.51)
  - Stage 2 (L5..L7): Linear Copy / Induction bottleneck (g dips to 0.42-0.45)
  - Stage 3 (L8..L11): Full Non-Commutative Spacetime Composition (G0 = 15-19%, g surges to 0.60-0.66)

Runs 8 causal interventions (baseline, stage1_copy, stage2_compose, stage3_copy,
top8_ind_compose, freeze_token_gates, all_copy, all_compose) measuring Code/Math/Prose
perplexity, exact induction copy accuracy, and the 60-item Code/Math/Reasoning suite,
plus full 12-layer 5-grade (G0..G4) & boost/rotation anatomy and 144-head circuit atlas.
"""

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
from ..m4_fused import m4_mul
from ..probes import grade_energy, spacetime_metrics
from .deep_probe_50m import eval_induction_copy_acc
from .eval_gpt import load_gpt_checkpoint, probe_head_circuit_atlas
from .probe_124m import ARMS, eval_probes_124m
from .probe_codemath_50m import DOMAIN_SNIPPETS

# Longer multi-paragraph held-out style snippets for sensitive Code / Math / Prose PPL causal surgery.
EVAL_TEXTS: dict[str, list[str]] = {
    "code": [
        DOMAIN_SNIPPETS["code"]
        + "\ndef quicksort(xs):\n    if len(xs) <= 1:\n        return xs\n"
        + "    pivot = xs[len(xs) // 2]\n    left = [x for x in xs if x < pivot]\n"
        + "    mid = [x for x in xs if x == pivot]\n    right = [x for x in xs if x > pivot]\n"
        + "    return quicksort(left) + mid + quicksort(right)\n",
        "class LRUCache:\n    def __init__(self, capacity: int):\n        self.cap = capacity\n"
        + "        self.data = {}\n        self.order = []\n\n"
        + "    def get(self, key: str):\n        if key not in self.data:\n            return -1\n"
        + "        self.order.remove(key)\n        self.order.append(key)\n        return self.data[key]\n\n"
        + "    def put(self, key: str, value: int) -> None:\n        if key in self.data:\n"
        + "            self.order.remove(key)\n        elif len(self.order) >= self.cap:\n"
        + "            oldest = self.order.pop(0)\n            del self.data[oldest]\n"
        + "        self.data[key] = value\n        self.order.append(key)\n",
    ],
    "math": [
        DOMAIN_SNIPPETS["math"]
        + " More generally, a ring R is commutative if xy = yx for all x, y in R. "
        + "The algebra of 4x4 real matrices M_4(R) is associative because (AB)C = A(BC), "
        + "yet non-commutative because there exist matrices A and B with AB != BA.",
        "Theorem: Every integer n >= 2 can be factored uniquely into a product of prime numbers up to order. "
        + "Proof: Existence follows by strong induction on n. If n is prime, we are done. "
        + "Otherwise n = a * b with 1 < a, b < n, and by the induction hypothesis both a and b are products of primes. "
        + "Uniqueness follows from Euclid's lemma: if a prime p divides a * b, then p divides a or p divides b.",
    ],
    "prose": [
        DOMAIN_SNIPPETS["prose"]
        + " A consequence of these postulates is time dilation: a clock moving relative to an observer "
        + "ticks more slowly than a clock at rest in the observer's frame, and lengths contract along the direction of motion.",
        "Deep below the ocean surface, hydrothermal vents release mineral-rich water heated by volcanic activity "
        + "beneath the Earth's crust. Entire ecosystems thrive around these vents without sunlight, relying instead on "
        + "chemosynthetic bacteria that convert hydrogen sulfide into organic nutrients.",
    ],
}


@torch.no_grad()
def eval_domain_ppls(model: CliffordGPT, enc, device: torch.device) -> dict[str, float]:
    out = {}
    for dom, texts in EVAL_TEXTS.items():
        losses = []
        for txt in texts:
            ids = enc.encode(txt)
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            _, loss = model(x, y)
            losses.append(float(loss.item()))
        mean_loss = float(np.mean(losses))
        out[dom] = round(math.exp(min(mean_loss, 20.0)), 3)
    out["mean_loss"] = round(float(np.mean([math.log(v) for v in out.values()])), 4)
    return out


@torch.no_grad()
def collect_mean_head_gates(model: CliffordGPT, enc, device: torch.device) -> list[torch.Tensor]:
    """Compute per-layer mean multivector gate vector (M,) across all domain evaluation texts."""
    accum = [torch.zeros(blk.attn.num_mvs, device=device) for blk in model.blocks]
    counts = 0
    for texts in EVAL_TEXTS.values():
        for txt in texts:
            ids = enc.encode(txt)
            x = torch.tensor([ids], dtype=torch.long, device=device)
            _, _, inters = model(x, return_intermediates=True)
            for li, inter in enumerate(inters):
                g = inter["attn"]["gate"]  # (1, T, M)
                accum[li] += g[0].float().mean(dim=0)
            counts += 1
    return [a / max(counts, 1) for a in accum]


def run_124m_causal_surgery(
    model: CliffordGPT,
    enc,
    device: torch.device,
    top_ind_heads: list[dict],
) -> dict[str, dict]:
    """Run 8 exact causal gate interventions on a token-gated 124M model."""
    is_sta = model.cfg.attn_mode == "geo-tok-gate"
    mvs_per_head = (model.cfg.d_model // model.cfg.n_heads) // 16
    mean_gates = collect_mean_head_gates(model, enc, device)

    # Save original _compose bound methods on each attention block.
    orig_composes = [blk.attn._compose for blk in model.blocks]

    def _restore() -> None:
        for blk, fn in zip(model.blocks, orig_composes):
            blk.attn._compose = fn

    def _make_override(attn, layer_idx: int, mode: str, ind_head_set: set[int]):
        def _compose_override(x: torch.Tensor, q_mv: torch.Tensor, c_mv: torch.Tensor):
            q_rms = (q_mv.float().pow(2).mean(dim=-1, keepdim=True) + attn.eps).sqrt().to(q_mv.dtype)
            q_hat = q_mv / q_rms
            prod = m4_mul(q_hat, c_mv, backend=attn.m4_backend) if is_sta else (q_hat * c_mv)

            assert attn.gate_proj is not None
            g_dyn = torch.sigmoid(attn.gate_proj(x).float())  # (B, T, M)

            if mode == "freeze_mean":
                g = mean_gates[layer_idx][None, None, :].expand_as(g_dyn)
            elif mode == "force_0":
                g = torch.zeros_like(g_dyn)
            elif mode == "force_1":
                g = torch.ones_like(g_dyn)
            elif mode == "force_heads_1":
                g = g_dyn.clone()
                for h in ind_head_set:
                    g[..., h * mvs_per_head : (h + 1) * mvs_per_head] = 1.0
            else:
                g = g_dyn

            g4 = g.unsqueeze(-1)
            denom = ((1.0 - g4).pow(2) + g4.pow(2)).sqrt()
            y = ((1.0 - g4) / denom).to(c_mv.dtype) * c_mv + (g4 / denom).to(c_mv.dtype) * prod
            return y, g.detach()

        return _compose_override

    def _measure() -> dict:
        ppls = eval_domain_ppls(model, enc, device)
        ind = eval_induction_copy_acc(model, device, n_seqs=24, half_len=24)
        probes = eval_probes_124m(model, enc, device)
        tot_c = sum(v["correct"] for v in probes.values())
        tot_n = sum(v["total"] for v in probes.values())
        return {
            "ppls": ppls,
            "ind_copy_acc": ind["acc"],
            "probes_overall_acc": round(tot_c / tot_n, 4),
            "py_var_acc": probes["python_var_tracking"]["acc"],
            "py_var_margin": probes["python_var_tracking"]["mean_margin"],
            "math_acc": probes["math_arithmetic_algebra"]["acc"],
            "math_margin": probes["math_arithmetic_algebra"]["mean_margin"],
            "noncomm_acc": probes["noncomm_order_reasoning"]["acc"],
            "noncomm_margin": probes["noncomm_order_reasoning"]["mean_margin"],
            "multihop_acc": probes["multi_hop_entity_tracking"]["acc"],
        }

    # Group top-8 induction heads by layer
    ind_by_layer: dict[int, set[int]] = {}
    for item in top_ind_heads[:8]:
        ind_by_layer.setdefault(int(item["layer"]), set()).add(int(item["head"]))

    interventions: list[tuple[str, dict[int, tuple[str, set[int]]]]] = [
        ("baseline", {}),
        ("freeze_token_gates", {li: ("freeze_mean", set()) for li in range(len(model.blocks))}),
        ("stage1_copy_L0_4", {li: ("force_0", set()) for li in range(0, 5)}),
        ("stage2_compose_L5_7", {li: ("force_1", set()) for li in range(5, 8)}),
        ("stage3_copy_L8_11", {li: ("force_0", set()) for li in range(8, 12)}),
        ("top8_ind_compose", {li: ("force_heads_1", hs) for li, hs in ind_by_layer.items()}),
        ("all_copy_g0", {li: ("force_0", set()) for li in range(len(model.blocks))}),
        ("all_compose_g1", {li: ("force_1", set()) for li in range(len(model.blocks))}),
    ]

    results = {}
    try:
        for name, layer_ops in interventions:
            _restore()
            for li, (mode, hs) in layer_ops.items():
                blk = model.blocks[li]
                blk.attn._compose = _make_override(blk.attn, li, mode, hs)
            res = _measure()
            results[name] = res
            print(
                f"    [{name:20s}] code_ppl={res['ppls']['code']:6.2f} math_ppl={res['ppls']['math']:6.2f} "
                f"prose_ppl={res['ppls']['prose']:6.2f} | ind={res['ind_copy_acc']:.3f} | "
                f"60p={res['probes_overall_acc']:.1%} math={res['math_acc']:.0%}({res['math_margin']:+.2f}) "
                f"noncomm={res['noncomm_acc']:.0%}({res['noncomm_margin']:+.2f})",
                flush=True,
            )
    finally:
        _restore()
    return results


@torch.no_grad()
def probe_12l_full_grade_and_token_traces(model: CliffordGPT, enc, device: torch.device) -> dict:
    """Extract complete 12-layer x 5-grade (G0..G4), boost ratio, and full token gate traces."""
    is_m4 = model.cfg.attn_mode.startswith("geo")
    out = {}
    for dom, text in DOMAIN_SNIPPETS.items():
        ids = enc.encode(text)
        toks = [enc.decode([i]) for i in ids]
        x = torch.tensor([ids], dtype=torch.long, device=device)
        _, _, inters = model(x, return_intermediates=True)

        grades_by_layer = []
        boost_by_layer = []
        timelike_by_layer = []
        tok_gate_layers = []

        for inter in inters:
            q = inter["attn"]["q_blade" if is_m4 else "q_m4"][0].float().reshape(-1, 16)
            ge = [round(float(v), 4) for v in grade_energy(q, 4).mean(dim=0).cpu().tolist()]
            st = spacetime_metrics(q, 3, 1)
            grades_by_layer.append(ge)
            boost_by_layer.append(round(float(st["boost_bivector_frac"]), 4))
            timelike_by_layer.append(round(float(st["timelike_vector_frac"]), 4))
            if "gate" in inter["attn"] and inter["attn"]["gate"].ndim == 3:
                tok_gate_layers.append(inter["attn"]["gate"][0].float().mean(dim=-1).cpu().tolist())

        entry: dict = {
            "tokens": toks,
            "grades_by_layer": grades_by_layer,  # (12, 5) -> G0..G4
            "boost_by_layer": boost_by_layer,
            "timelike_by_layer": timelike_by_layer,
        }
        if tok_gate_layers:
            arr = np.asarray(tok_gate_layers)  # (12, T)
            entry["layer_mean_gate"] = [round(float(v), 4) for v in arr.mean(axis=1)]
            entry["layer_std_gate"] = [round(float(v), 4) for v in arr.std(axis=1)]
            entry["stage1_L0_4_tok_gate"] = [round(float(v), 4) for v in arr[:5].mean(axis=0)]
            entry["stage2_L5_7_tok_gate"] = [round(float(v), 4) for v in arr[5:8].mean(axis=0)]
            entry["stage3_L8_11_tok_gate"] = [round(float(v), 4) for v in arr[8:].mean(axis=0)]
        out[dom] = entry
    return out


def main() -> None:
    root = Path("results/phase6_codemath_124m")
    out_dir = root / "deep_probes"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(pick_device())
    enc = tiktoken.get_encoding("gpt2")

    payload: dict[str, dict] = {}
    for arm in ARMS:
        ckpt_path = root / arm / "models" / f"124m_{arm}_s1" / "best.pt"
        print(f"\n=== Deep 124M Probe: {arm} on {device} ===", flush=True)
        model, _ = load_gpt_checkpoint(ckpt_path, device)
        atlas = probe_head_circuit_atlas(model, device, n_seqs=20, half_len=32)
        base_ppls = eval_domain_ppls(model, enc, device)
        traces = probe_12l_full_grade_and_token_traces(model, enc, device)

        arm_data: dict = {
            "arm": arm,
            "baseline_ppls": base_ppls,
            "circuit_atlas": atlas,
            "domain_traces": traces,
        }
        if model.cfg.attn_mode in ("geo-tok-gate", "diag-tok-gate"):
            # Sort all 144 heads by induction score to pass top-8 for surgical ablation
            flat_heads = []
            for li, row in enumerate(atlas["layers"]):
                for hi, ind_val in enumerate(row["induction"]):
                    g_val = row["gate"][hi] if row["gate"] else None
                    flat_heads.append({"layer": li, "head": hi, "induction": ind_val, "gate": g_val})
            flat_heads.sort(key=lambda r: r["induction"], reverse=True)
            arm_data["top8_ind_heads"] = flat_heads[:8]
            arm_data["causal_surgery"] = run_124m_causal_surgery(model, enc, device, flat_heads[:8])
        payload[arm] = arm_data

        del model
        if device.type == "mps":
            torch.mps.empty_cache()

    (out_dir / "deep_probes_124m.json").write_text(json.dumps(payload, indent=2) + "\n")

    md = ["# Phase 6: 124M Deep Causal Stage-Surgery & 12-Layer Spacetime Geometry", ""]
    for arm in ("sta-tok-swiglu", "diag-tok-swiglu"):
        cs = payload[arm]["causal_surgery"]
        md += [
            f"## Causal Gate Surgery — `{arm}` (124M × 2.5B)",
            "| Intervention | Code PPL | Math PPL | Prose PPL | Induction Copy | 60-Probe Acc | Math Alg | Non-Comm Order |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, r in cs.items():
            md.append(
                f"| `{name}` | {r['ppls']['code']:.2f} | {r['ppls']['math']:.2f} | {r['ppls']['prose']:.2f} | "
                f"**{r['ind_copy_acc']:.1%}** | **{r['probes_overall_acc']:.1%}** | "
                f"{r['math_acc']:.0%} ({r['math_margin']:+.2f}) | {r['noncomm_acc']:.0%} ({r['noncomm_margin']:+.2f}) |"
            )
        md.append("")

    md += [
        "## 12-Layer 5-Grade Spacetime Anatomy (`sta-tok-swiglu`, Math Domain `L0 -> L11`)",
        "| Layer | Stage | Mean `g(x)` | `G0` Scalar | `G1` 4-Vec | `G2` Rot/Boost | `G3` Trivec | `G4` Pseudo | Boost Frac |",
        "| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    st_math = payload["sta-tok-swiglu"]["domain_traces"]["math"]
    for li in range(12):
        stage = "1: Lie Perturb" if li <= 4 else ("2: Copy Bottleneck" if li <= 7 else "3: Clifford Compose")
        g_arr = st_math["grades_by_layer"][li]
        g_m = st_math["layer_mean_gate"][li]
        bf = st_math["boost_by_layer"][li]
        md.append(
            f"| L{li} | {stage} | `{g_m:.3f}` | **{g_arr[0]:.3f}** | {g_arr[1]:.3f} | {g_arr[2]:.3f} | {g_arr[3]:.3f} | {g_arr[4]:.3f} | {bf:.3f} |"
        )

    (out_dir / "summary.md").write_text("\n".join(md) + "\n")
    print(f"\nWrote {out_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
