"""Standalone Live 124M Model Comparison, Trace & Causal Surgery Server.

Serves ``inspector/`` on http://127.0.0.1:8767 with all three trained Phase 6
124M GPT-2 Small models (``std-swiglu``, ``diag-tok-swiglu``, ``sta-tok-swiglu``)
held hot in memory on Apple Silicon MPS / CUDA / CPU.

Endpoints:
  - ``GET  /api/health``        -> device, loaded arms, top-8 induction heads, curated presets
  - ``POST /api/generate``      -> 3-way Free-Run or Lockstep generation + per-token probabilities,
                                   disagreement (KL), 3-stage gate g(x_t) & G0/grade telemetry,
                                   and live causal gate surgery (including Normal vs. Surgeried diff)
  - ``POST /api/inspect_step``  -> on-demand deep microscope at any token position:
                                   12-layer Logit Lens (L0..L11), 12x12 (144-head) live gate grid,
                                   and 12-layer x 5-grade (G0..G4) Clifford blade spectrum.

Usage:
    uv run python scripts/serve_124m_inspector.py --port 8767
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from gdnn.algebra import pick_device
from gdnn.experiments.deep_probe_124m import collect_mean_head_gates
from gdnn.experiments.eval_gpt import load_gpt_checkpoint
from gdnn.gpt import CliffordGPT
from gdnn.m4_fused import m4_mul
from gdnn.probes import grade_energy, spacetime_metrics

ROOT = Path(__file__).resolve().parent.parent
INSPECTOR_DIR = ROOT / "inspector"
PHASE6_ROOT = ROOT / "results" / "phase6_codemath_124m"
DEEP_PROBES_JSON = PHASE6_ROOT / "deep_probes" / "deep_probes_124m.json"

ARM_ORDER = ["std-swiglu", "diag-tok-swiglu", "sta-tok-swiglu"]

PRESETS: list[dict[str, str]] = [
    {
        "id": "algebra",
        "label": "Algebra Step-by-Step",
        "domain": "math",
        "prompt": "If 3x + 7 = 22, we solve for x step by step:\n3x =",
    },
    {
        "id": "noncomm",
        "label": "Non-Commutative Matrices",
        "domain": "math",
        "prompt": "Let A and B be 4x4 matrices with AB != BA. Unlike real numbers where xy = yx, multiplying A and B in reverse order gives",
    },
    {
        "id": "py_var",
        "label": "Python Variable Tracking",
        "domain": "code",
        "prompt": "x = 12\ny = 5\nz = x + y\nx = 99\n# Print the value of z (unchanged by reassigning x):\nprint(z)  # output:",
    },
    {
        "id": "py_algo",
        "label": "Python Binary Search",
        "domain": "code",
        "prompt": "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n",
    },
    {
        "id": "induction",
        "label": "Induction Copy Trap",
        "domain": "copy",
        "prompt": "Alpha-7 -> Kestrel; Beta-4 -> Falcon; Gamma-9 -> Osprey; Alpha-7 -> Kestrel; Beta-4 ->",
    },
    {
        "id": "multihop",
        "label": "Multi-Hop Entity Chain",
        "domain": "reasoning",
        "prompt": "Alice gave the silver key to Bob. Bob passed the silver key to Carol. Later, Carol opened the locked chest using the",
    },
    {
        "id": "relativity",
        "label": "Spacetime Physics",
        "domain": "prose",
        "prompt": "In special relativity, the spacetime interval s^2 = c^2 t^2 - x^2 - y^2 - z^2 is invariant under Lorentz transformations because",
    },
]


def _decode_tok(enc, tid: int) -> str:
    return enc.decode([int(tid)])


def _build_layer_ops(
    surgery: dict[str, Any] | None,
    top_ind_heads: list[dict[str, Any]],
) -> dict[int, tuple[str, set[int]]]:
    """Translate a surgery specification into per-layer override instructions."""
    if not surgery:
        return {}
    preset = str(surgery.get("preset", "none"))
    if preset == "none":
        return {}
    if preset == "freeze_token_gates":
        return {li: ("freeze_mean", set()) for li in range(12)}
    if preset == "stage1_copy":
        return {li: ("force_0", set()) for li in range(0, 5)}
    if preset == "stage2_compose":
        return {li: ("force_1", set()) for li in range(5, 8)}
    if preset == "stage3_copy":
        return {li: ("force_0", set()) for li in range(8, 12)}
    if preset == "all_copy":
        return {li: ("force_0", set()) for li in range(12)}
    if preset == "all_compose":
        return {li: ("force_1", set()) for li in range(12)}
    if preset == "top8_ind_compose":
        by_layer: dict[int, set[int]] = {}
        for item in top_ind_heads[:8]:
            by_layer.setdefault(int(item["layer"]), set()).add(int(item["head"]))
        return {li: ("force_heads_1", hs) for li, hs in by_layer.items()}
    if preset == "custom":
        stages = surgery.get("stages") or {}
        ops: dict[int, tuple[str, set[int]]] = {}
        stage_ranges = [("s1", range(0, 5)), ("s2", range(5, 8)), ("s3", range(8, 12))]
        for sk, rng in stage_ranges:
            val = str(stages.get(sk, "auto"))
            if val == "copy":
                for li in rng:
                    ops[li] = ("force_0", set())
            elif val == "compose":
                for li in rng:
                    ops[li] = ("force_1", set())
            elif val == "freeze":
                for li in rng:
                    ops[li] = ("freeze_mean", set())
        if surgery.get("flip_top8"):
            by_layer = {}
            for item in top_ind_heads[:8]:
                by_layer.setdefault(int(item["layer"]), set()).add(int(item["head"]))
            for li, hs in by_layer.items():
                if li not in ops:
                    ops[li] = ("force_heads_1", hs)
        return ops
    return {}


class SurgeryContext:
    """Context manager that temporarily patches token-gated attention _compose methods."""

    def __init__(
        self,
        model: CliffordGPT,
        layer_ops: dict[int, tuple[str, set[int]]],
        mean_gates: list[torch.Tensor] | None,
    ):
        self.model = model
        self.layer_ops = layer_ops
        self.mean_gates = mean_gates
        self._orig: list[Any] = []

    def __enter__(self):
        if not self.layer_ops or self.model.cfg.attn_mode == "std":
            return self
        is_sta = self.model.cfg.attn_mode == "geo-tok-gate"
        mvs_per_head = (self.model.cfg.d_model // self.model.cfg.n_heads) // 16
        self._orig = [blk.attn._compose for blk in self.model.blocks]

        for li, (mode, ind_heads) in self.layer_ops.items():
            attn = self.model.blocks[li].attn
            mean_g = self.mean_gates[li] if self.mean_gates is not None else None

            def _make(a=attn, m=mode, hs=ind_heads, mg=mean_g):
                def _override(x: torch.Tensor, q_mv: torch.Tensor, c_mv: torch.Tensor):
                    q_rms = (q_mv.float().pow(2).mean(dim=-1, keepdim=True) + a.eps).sqrt().to(q_mv.dtype)
                    q_hat = q_mv / q_rms
                    prod = m4_mul(q_hat, c_mv, backend=a.m4_backend) if is_sta else (q_hat * c_mv)
                    assert a.gate_proj is not None
                    g_dyn = torch.sigmoid(a.gate_proj(x).float())
                    if m == "freeze_mean" and mg is not None:
                        g = mg[None, None, :].expand_as(g_dyn)
                    elif m == "force_0":
                        g = torch.zeros_like(g_dyn)
                    elif m == "force_1":
                        g = torch.ones_like(g_dyn)
                    elif m == "force_heads_1":
                        g = g_dyn.clone()
                        for h in hs:
                            g[..., h * mvs_per_head : (h + 1) * mvs_per_head] = 1.0
                    else:
                        g = g_dyn
                    g4 = g.unsqueeze(-1)
                    denom = ((1.0 - g4).pow(2) + g4.pow(2)).sqrt()
                    y = ((1.0 - g4) / denom).to(c_mv.dtype) * c_mv + (g4 / denom).to(c_mv.dtype) * prod
                    return y, g.detach()

                return _override

            attn._compose = _make()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._orig:
            for blk, fn in zip(self.model.blocks, self._orig):
                blk.attn._compose = fn
            self._orig = []


@torch.no_grad()
def _sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    rng: torch.Generator,
) -> int:
    """Sample or greedily pick next token from 1D logits tensor (V,)."""
    if temperature <= 1e-4:
        return int(logits.argmax(dim=-1).item())
    scaled = logits.float() / max(temperature, 1e-4)
    probs = F.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        mask = cum - sorted_probs > top_p
        sorted_probs[mask] = 0.0
        sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-12)
        pick = torch.multinomial(sorted_probs.cpu(), num_samples=1, generator=rng)
        return int(sorted_idx[pick.item()].item())
    pick = torch.multinomial(probs.cpu(), num_samples=1, generator=rng)
    return int(pick.item())


@torch.no_grad()
def generate_ids(
    model: CliffordGPT,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    device: torch.device,
) -> list[int]:
    """Generate autoregressive continuation token IDs."""
    ids = list(prompt_ids)
    rng = torch.Generator(device="cpu")
    rng.manual_seed(int(seed))
    max_ctx = model.cfg.context_len

    for _ in range(max_new_tokens):
        window = ids[-max_ctx:]
        x = torch.tensor([window], dtype=torch.long, device=device)
        logits, _ = model(x)
        next_id = _sample_next_token(logits[0, -1], temperature, top_p, rng)
        ids.append(next_id)
    return ids


@torch.no_grad()
def trace_sequence(
    model: CliffordGPT,
    enc,
    full_ids: list[int],
    prompt_len: int,
    device: torch.device,
    top_k: int = 8,
) -> dict[str, Any]:
    """Single full-sequence forward pass collecting next-token probs, gates, and G0 telemetry."""
    x = torch.tensor([full_ids], dtype=torch.long, device=device)
    logits, _, inters = model(x, return_intermediates=True)  # logits: (1, T, V)
    t_len = len(full_ids)
    is_sta = model.cfg.attn_mode == "geo-tok-gate"
    has_tok_gate = model.cfg.attn_mode in ("geo-tok-gate", "diag-tok-gate")

    logits_f = logits[0].float()  # (T, V)
    log_probs = F.log_softmax(logits_f, dim=-1)
    probs = log_probs.exp()
    entropy = (-(probs * log_probs).sum(dim=-1)).cpu().tolist()

    # Top-k next-token predictions at every position t (predicting token t+1)
    top_vals, top_idxs = torch.topk(probs, k=top_k, dim=-1)
    top_vals_cpu = top_vals.cpu().tolist()
    top_idxs_cpu = top_idxs.cpu().tolist()

    # Probability & rank assigned to the ACTUAL next token at position t+1
    actual_prob: list[float | None] = [None] * t_len
    actual_logp: list[float | None] = [None] * t_len
    actual_rank: list[int | None] = [None] * t_len
    for t in range(t_len - 1):
        nxt = full_ids[t + 1]
        p_nxt = float(probs[t, nxt].item())
        lp_nxt = float(log_probs[t, nxt].item())
        rk = int((probs[t] > p_nxt).sum().item()) + 1
        actual_prob[t + 1] = round(p_nxt, 5)
        actual_logp[t + 1] = round(lp_nxt, 4)
        actual_rank[t + 1] = rk

    top_k_list = []
    for t in range(t_len):
        preds = []
        for pv, idx in zip(top_vals_cpu[t], top_idxs_cpu[t]):
            preds.append({
                "id": int(idx),
                "tok": _decode_tok(enc, idx),
                "p": round(float(pv), 4),
            })
        top_k_list.append(preds)

    # Extract per-token 12-layer gates and Grade-0 scalar identity energy
    layer_gates = []  # (12, T)
    layer_g0 = []  # (12, T)
    for inter in inters:
        q = inter["attn"]["q_blade" if is_sta else "q_m4"][0].float()  # (T, M, 16)
        ge = grade_energy(q, 4)  # (T, M, 5)
        g0_t = ge[..., 0].mean(dim=-1).cpu().tolist()  # (T,)
        layer_g0.append([round(float(v), 4) for v in g0_t])
        if has_tok_gate and "gate" in inter["attn"]:
            g_t = inter["attn"]["gate"][0].float().mean(dim=-1).cpu().tolist()  # (T,)
            layer_gates.append([round(float(v), 4) for v in g_t])

    g0_arr = np.asarray(layer_g0, dtype=np.float32)  # (12, T)
    g0_stages = {
        "s1": [round(float(v), 4) for v in g0_arr[:5].mean(axis=0)],
        "s2": [round(float(v), 4) for v in g0_arr[5:8].mean(axis=0)],
        "s3": [round(float(v), 4) for v in g0_arr[8:].mean(axis=0)],
        "all": [round(float(v), 4) for v in g0_arr.mean(axis=0)],
    }

    stage_gates = None
    if layer_gates:
        g_arr = np.asarray(layer_gates, dtype=np.float32)  # (12, T)
        stage_gates = {
            "s1": [round(float(v), 4) for v in g_arr[:5].mean(axis=0)],
            "s2": [round(float(v), 4) for v in g_arr[5:8].mean(axis=0)],
            "s3": [round(float(v), 4) for v in g_arr[8:].mean(axis=0)],
        }

    # Mean negative log-likelihood on generated region
    gen_lps = [lp for lp in actual_logp[prompt_len:] if lp is not None]
    mean_gen_nll = round(float(-np.mean(gen_lps)), 4) if gen_lps else None
    gen_ppl = round(math.exp(min(mean_gen_nll, 20.0)), 2) if mean_gen_nll is not None else None

    return {
        "token_ids": [int(i) for i in full_ids],
        "tokens": [_decode_tok(enc, i) for i in full_ids],
        "text": enc.decode(full_ids),
        "generated_text": enc.decode(full_ids[prompt_len:]),
        "prompt_len": prompt_len,
        "actual_prob": actual_prob,
        "actual_logp": actual_logp,
        "actual_rank": actual_rank,
        "entropy": [round(float(e), 3) for e in entropy],
        "top_k": top_k_list,
        "stage_gates": stage_gates,
        "layer_gates": layer_gates if layer_gates else None,
        "g0_stages": g0_stages,
        "gen_nll": mean_gen_nll,
        "gen_ppl": gen_ppl,
    }


def _compute_disagreement_strip(
    traces_by_arm: dict[str, dict[str, Any]],
    length: int,
) -> list[dict[str, float]]:
    """Compute per-position 3-way top-k JS/TV disagreement across arms on shared prefix/lockstep."""
    arms = [a for a in ARM_ORDER if a in traces_by_arm]
    out = []
    for t in range(length):
        # Build union over top-k vocab across arms at position t
        vocab: set[int] = set()
        dists: dict[str, dict[int, float]] = {}
        for a in arms:
            d = {}
            for item in traces_by_arm[a]["top_k"][t]:
                tid = item["id"]
                vocab.add(tid)
                d[tid] = item["p"]
            dists[a] = d
        # Pairwise TV distance (0..1) on top-k support + sta vs diag TV
        def _tv(a1: str, a2: str) -> float:
            d1, d2 = dists[a1], dists[a2]
            s = sum(abs(d1.get(k, 0.0) - d2.get(k, 0.0)) for k in vocab)
            rem1 = max(0.0, 1.0 - sum(d1.values()))
            rem2 = max(0.0, 1.0 - sum(d2.values()))
            return min(1.0, 0.5 * (s + abs(rem1 - rem2)))

        tv_sd = _tv("sta-tok-swiglu", "diag-tok-swiglu") if "sta-tok-swiglu" in dists and "diag-tok-swiglu" in dists else 0.0
        tv_ss = _tv("sta-tok-swiglu", "std-swiglu") if "sta-tok-swiglu" in dists and "std-swiglu" in dists else 0.0
        tv_ds = _tv("diag-tok-swiglu", "std-swiglu") if "diag-tok-swiglu" in dists and "std-swiglu" in dists else 0.0
        max_tv = max(tv_sd, tv_ss, tv_ds)
        top1_agree = len({traces_by_arm[a]["top_k"][t][0]["id"] for a in arms}) == 1
        out.append({
            "max_tv": round(max_tv, 4),
            "sta_vs_diag": round(tv_sd, 4),
            "sta_vs_std": round(tv_ss, 4),
            "top1_agree": top1_agree,
        })
    return out


@torch.no_grad()
def inspect_step_deep(
    model: CliffordGPT,
    enc,
    token_ids: list[int],
    pos: int,
    device: torch.device,
) -> dict[str, Any]:
    """Deep single-position microscope: 12-layer Logit Lens, 12x12 head gates, 12x5 grade spectrum."""
    pos = max(0, min(pos, len(token_ids) - 1))
    prefix = token_ids[: pos + 1]
    x = torch.tensor([prefix], dtype=torch.long, device=device)
    _, t = x.shape
    cos = model.rope_cos[:, :, :t, :]
    sin = model.rope_sin[:, :, :t, :]

    is_sta = model.cfg.attn_mode == "geo-tok-gate"
    has_tok_gate = model.cfg.attn_mode in ("geo-tok-gate", "diag-tok-gate")
    n_heads = model.cfg.n_heads
    mvs_per_head = (model.cfg.d_model // n_heads) // 16

    h = model.tok_emb(x)
    layer_lens = []
    head_gates = []  # (12, 12)
    grade_matrix = []  # (12, 5)
    boost_by_layer = []

    final_h_list = []
    for li, blk in enumerate(model.blocks):
        h, blk_inter = blk(h, cos, sin, return_intermediates=True)
        final_h_list.append(h[:, -1:, :])  # (1, 1, C)

        # 5-grade spectrum & boost ratio at this exact token
        q_pos = blk_inter["attn"]["q_blade" if is_sta else "q_m4"][0, -1].float()  # (M, 16)
        ge = grade_energy(q_pos, 4).mean(dim=0).cpu().tolist()
        grade_matrix.append([round(float(v), 4) for v in ge])
        st = spacetime_metrics(q_pos, 3, 1)
        boost_by_layer.append(round(float(st["boost_bivector_frac"]), 4))

        if has_tok_gate and "gate" in blk_inter["attn"]:
            g_pos = blk_inter["attn"]["gate"][0, -1].float().view(n_heads, mvs_per_head).mean(dim=-1)
            head_gates.append([round(float(v), 4) for v in g_pos.cpu().tolist()])

    # Final prediction to track its rank/prob through every intermediate layer
    final_logits = model.lm_head(model.ln_f(final_h_list[-1]))[0, 0].float()
    final_probs = F.softmax(final_logits, dim=-1)
    top8_p, top8_i = torch.topk(final_probs, k=8)
    final_top1_id = int(top8_i[0].item())
    final_top1_tok = _decode_tok(enc, final_top1_id)

    for li, h_last in enumerate(final_h_list):
        lg = model.lm_head(model.ln_f(h_last))[0, 0].float()
        pr = F.softmax(lg, dim=-1)
        tp, ti = torch.topk(pr, k=3)
        p_target = float(pr[final_top1_id].item())
        ent = float(-(pr * torch.log(pr.clamp_min(1e-12))).sum().item())
        layer_lens.append({
            "layer": li,
            "top3": [{"tok": _decode_tok(enc, int(i)), "id": int(i), "p": round(float(p), 4)} for p, i in zip(tp.cpu().tolist(), ti.cpu().tolist())],
            "final_top1_p": round(p_target, 4),
            "entropy": round(ent, 2),
        })

    return {
        "pos": pos,
        "token": _decode_tok(enc, token_ids[pos]),
        "final_top1": {"id": final_top1_id, "tok": final_top1_tok, "p": round(float(top8_p[0].item()), 4)},
        "top8": [{"id": int(i), "tok": _decode_tok(enc, int(i)), "p": round(float(p), 4)} for p, i in zip(top8_p.cpu().tolist(), top8_i.cpu().tolist())],
        "logit_lens": layer_lens,
        "head_gates": head_gates if head_gates else None,
        "grades_by_layer": grade_matrix,
        "boost_by_layer": boost_by_layer,
    }


def make_handler(
    models: dict[str, CliffordGPT],
    mean_gates: dict[str, list[torch.Tensor]],
    top8_ind_heads: dict[str, list[dict[str, Any]]],
    enc,
    device: torch.device,
):
    infer_lock = threading.Lock()

    class InspectorHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(INSPECTOR_DIR), **kwargs)

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/api/health":
                self._send_json({
                    "ok": True,
                    "device": str(device),
                    "arms": [a for a in ARM_ORDER if a in models],
                    "top8_ind_heads": top8_ind_heads,
                    "presets": PRESETS,
                })
                return
            super().do_GET()

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception as exc:
                self._send_json({"error": f"invalid json: {exc}"}, status=400)
                return

            if self.path == "/api/generate":
                self._handle_generate(req)
            elif self.path == "/api/inspect_step":
                self._handle_inspect_step(req)
            else:
                self._send_json({"error": "not found"}, status=404)

        def _handle_generate(self, req: dict[str, Any]) -> None:
            t0 = time.perf_counter()
            try:
                prompt = str(req.get("prompt", ""))
                forced_ids = req.get("prompt_ids")
                if forced_ids is not None:
                    prompt_ids = [int(i) for i in forced_ids][:256]
                else:
                    if not prompt.strip():
                        self._send_json({"error": "empty prompt"}, status=400)
                        return
                    prompt_ids = enc.encode(prompt)[:256]
                if not prompt_ids:
                    self._send_json({"error": "empty prompt tokens"}, status=400)
                    return

                max_new = max(1, min(96, int(req.get("max_new_tokens", 32))))
                temperature = max(0.0, min(1.5, float(req.get("temperature", 0.0))))
                top_p = max(0.1, min(1.0, float(req.get("top_p", 0.95))))
                seed = int(req.get("seed", 42))
                mode = str(req.get("mode", "free"))  # "free" | "lockstep"
                spine_arm = str(req.get("spine_arm", "sta-tok-swiglu"))
                if spine_arm not in models:
                    spine_arm = next(iter(models.keys()))

                surgery = req.get("surgery") or {"preset": "none"}
                surgery_preset = str(surgery.get("preset", "none"))
                surgery_target = str(surgery.get("target", "both"))  # "both" | "sta-tok-swiglu" | "diag-tok-swiglu"
                compare_surgery = bool(req.get("compare_surgery", True)) and surgery_preset != "none"

                def _surgery_applies(arm: str) -> bool:
                    if surgery_preset == "none" or arm == "std-swiglu":
                        return False
                    return surgery_target == "both" or surgery_target == arm

                with infer_lock:
                    traces: dict[str, dict[str, Any]] = {}
                    surgeried: dict[str, dict[str, Any]] = {}

                    if mode == "lockstep":
                        # Generate spine once (optionally under surgery if !compare_surgery)
                        spine_ops = _build_layer_ops(surgery, top8_ind_heads.get(spine_arm, [])) if (not compare_surgery and _surgery_applies(spine_arm)) else {}
                        with SurgeryContext(models[spine_arm], spine_ops, mean_gates.get(spine_arm)):
                            spine_ids = generate_ids(models[spine_arm], prompt_ids, max_new, temperature, top_p, seed, device)

                        for arm in ARM_ORDER:
                            if arm not in models:
                                continue
                            ops = _build_layer_ops(surgery, top8_ind_heads.get(arm, [])) if (not compare_surgery and _surgery_applies(arm)) else {}
                            with SurgeryContext(models[arm], ops, mean_gates.get(arm)):
                                traces[arm] = trace_sequence(models[arm], enc, spine_ids, len(prompt_ids), device, top_k=8)
                            if compare_surgery and _surgery_applies(arm):
                                s_ops = _build_layer_ops(surgery, top8_ind_heads.get(arm, []))
                                with SurgeryContext(models[arm], s_ops, mean_gates.get(arm)):
                                    s_ids = generate_ids(models[arm], prompt_ids, max_new, temperature, top_p, seed, device)
                                    surgeried[arm] = trace_sequence(models[arm], enc, s_ids, len(prompt_ids), device, top_k=8)

                        disagreement = _compute_disagreement_strip(traces, len(spine_ids))
                    else:
                        # Free-running independent 3-way rollouts
                        for arm in ARM_ORDER:
                            if arm not in models:
                                continue
                            ops = _build_layer_ops(surgery, top8_ind_heads.get(arm, [])) if (not compare_surgery and _surgery_applies(arm)) else {}
                            with SurgeryContext(models[arm], ops, mean_gates.get(arm)):
                                full_ids = generate_ids(models[arm], prompt_ids, max_new, temperature, top_p, seed, device)
                                traces[arm] = trace_sequence(models[arm], enc, full_ids, len(prompt_ids), device, top_k=8)
                            if compare_surgery and _surgery_applies(arm):
                                s_ops = _build_layer_ops(surgery, top8_ind_heads.get(arm, []))
                                with SurgeryContext(models[arm], s_ops, mean_gates.get(arm)):
                                    s_ids = generate_ids(models[arm], prompt_ids, max_new, temperature, top_p, seed, device)
                                    surgeried[arm] = trace_sequence(models[arm], enc, s_ids, len(prompt_ids), device, top_k=8)

                        # Shared prompt prefix disagreement (always exact across all 3 arms!)
                        disagreement = _compute_disagreement_strip(traces, len(prompt_ids))

                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                self._send_json({
                    "prompt_text": enc.decode(prompt_ids),
                    "prompt_ids": prompt_ids,
                    "prompt_tokens": [_decode_tok(enc, i) for i in prompt_ids],
                    "prompt_len": len(prompt_ids),
                    "mode": mode,
                    "spine_arm": spine_arm if mode == "lockstep" else None,
                    "surgery": surgery,
                    "compare_surgery": compare_surgery,
                    "traces": traces,
                    "surgeried": surgeried,
                    "disagreement": disagreement,
                    "elapsed_ms": elapsed_ms,
                })
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)

        def _handle_inspect_step(self, req: dict[str, Any]) -> None:
            t0 = time.perf_counter()
            try:
                token_ids = [int(i) for i in (req.get("token_ids") or [])]
                if not token_ids:
                    self._send_json({"error": "empty token_ids"}, status=400)
                    return
                pos = int(req.get("pos", len(token_ids) - 1))
                arm_focus = str(req.get("arm", "sta-tok-swiglu"))
                all_arms = bool(req.get("all_arms", True))
                surgery = req.get("surgery") or {"preset": "none"}
                surgery_preset = str(surgery.get("preset", "none"))
                surgery_target = str(surgery.get("target", "both"))
                apply_surgery = bool(req.get("apply_surgery", False))

                target_arms = [a for a in ARM_ORDER if a in models] if all_arms else ([arm_focus] if arm_focus in models else [])
                out: dict[str, Any] = {}
                with infer_lock:
                    for arm in target_arms:
                        use_s = apply_surgery and surgery_preset != "none" and arm != "std-swiglu" and (surgery_target == "both" or surgery_target == arm)
                        ops = _build_layer_ops(surgery, top8_ind_heads.get(arm, [])) if use_s else {}
                        with SurgeryContext(models[arm], ops, mean_gates.get(arm)):
                            out[arm] = inspect_step_deep(models[arm], enc, token_ids, pos, device)

                self._send_json({
                    "pos": pos,
                    "arm_focus": arm_focus,
                    "apply_surgery": apply_surgery,
                    "results": out,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                })
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)

        def log_message(self, fmt: str, *args) -> None:
            if args and str(args[0]).startswith("POST /api/"):
                super().log_message(fmt, *args)

    return InspectorHandler


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8767)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = torch.device(args.device or pick_device())
    enc = tiktoken.get_encoding("gpt2")

    # Load pre-discovered top-8 induction heads from deep_probes_124m.json if available
    top8_ind_heads: dict[str, list[dict[str, Any]]] = {}
    if DEEP_PROBES_JSON.exists():
        dp = json.loads(DEEP_PROBES_JSON.read_text(encoding="utf-8"))
        for arm in ARM_ORDER:
            if arm in dp and dp[arm].get("top8_ind_heads"):
                top8_ind_heads[arm] = dp[arm]["top8_ind_heads"]

    models: dict[str, CliffordGPT] = {}
    mean_gates: dict[str, list[torch.Tensor]] = {}
    for arm in ARM_ORDER:
        ckpt = PHASE6_ROOT / arm / "models" / f"124m_{arm}_s1" / "best.pt"
        if not ckpt.exists():
            print(f"[warn] missing checkpoint: {ckpt}", flush=True)
            continue
        print(f"Loading 124M {arm} -> {device} ...", flush=True)
        model, _ = load_gpt_checkpoint(ckpt, device)
        model.eval()
        models[arm] = model
        if model.cfg.attn_mode in ("geo-tok-gate", "diag-tok-gate"):
            mean_gates[arm] = collect_mean_head_gates(model, enc, device)

    if not models:
        raise SystemExit(f"No 124M checkpoints found under {PHASE6_ROOT}")

    server = ThreadingHTTPServer((args.host, args.port), make_handler(models, mean_gates, top8_ind_heads, enc, device))
    print(f"\n124M Live Trace & Surgery Studio LIVE at http://{args.host}:{args.port} ({len(models)} models on {device})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)


if __name__ == "__main__":
    main()
