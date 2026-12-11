"""GPT-scale Transformer with native M_4(R) Spacetime Algebra Cl(3, 1) attention and FFN.

Designed for real-world language modeling (50M / 124M+ scale on FineWeb-Edu) with
standard modern Transformer components (RoPE, RMSNorm, QK-Norm, FlashAttention SDPA,
weight-tied GPT-2 BPE embeddings) and exact iso-parameter comparisons across:

    std-swiglu       Standard causal SDPA + SwiGLU baseline
    diag-swiglu      1D balanced-gated Hadamard attention + SwiGLU control
    sta-swiglu       Cl(3, 1) native-M4 balanced-gated attention + SwiGLU (Phase 4C winner)
    sta-full         Cl(3, 1) native-M4 balanced-gated attention + Cl(3, 1) GeoGLU (activation-free)
    sta-tok-swiglu   Token-conditioned Cl(3, 1) gated attention + SwiGLU
    sta-tok-full     Token-conditioned Cl(3, 1) gated attention + Cl(3, 1) GeoGLU

Every hidden multivector in ``sta-*`` arms lives natively in orthonormal ``M_4(R)``
coordinates (exact Euclidean isometry to ``Cl(3, 1)`` blades), eliminating per-layer
basis transforms while allowing exact lossless conversion back to ``Cl(3, 1)`` blades
via :func:`gdnn.m4_fused.m4_to_blades` for spacetime interpretability probing.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .m4_fused import m4_geo_gate, m4_headsplit_gate, m4_hybrid_gate, m4_mul, m4_to_blades

GPT_ARMS: dict[str, tuple[str, str]] = {
    "std-swiglu": ("std", "swiglu"),
    "diag-swiglu": ("diag-res-gate", "swiglu"),
    "diag-tok-swiglu": ("diag-tok-gate", "swiglu"),
    "sta-swiglu": ("geo-gate", "swiglu"),
    "sta-full": ("geo-gate", "geoglu"),
    "sta-tok-swiglu": ("geo-tok-gate", "swiglu"),
    "sta-tok-full": ("geo-tok-gate", "geoglu"),
    "hybrid-swiglu": ("hybrid-gate", "swiglu"),
    "hybrid-tok-swiglu": ("hybrid-tok-gate", "swiglu"),
    "headsplit-swiglu": ("headsplit-gate", "swiglu"),
    "headsplit-tok-swiglu": ("headsplit-tok-gate", "swiglu"),
}

GPT_PRESETS: dict[str, dict[str, int]] = {
    "tiny": dict(d_model=256, n_layers=4, n_heads=4, d_ff=704, context_len=256),
    "50m": dict(d_model=512, n_layers=8, n_heads=8, d_ff=1408, context_len=1024),
    "124m": dict(d_model=768, n_layers=12, n_heads=12, d_ff=2048, context_len=1024),
}


@dataclass
class GPTConfig:
    vocab_size: int = 50304  # GPT-2 50,257 padded to multiple of 64 for Tensor Cores
    context_len: int = 1024
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 1408
    attn_mode: str = "std"  # std | diag-res-gate | geo-gate | geo-tok-gate
    ffn_mode: str = "swiglu"  # swiglu | geoglu
    m4_backend: str = "unrolled"  # unrolled | bmm | triton
    rope_base: float = 10000.0
    qk_norm: bool = True
    eps: float = 1e-6

    @classmethod
    def from_preset(cls, preset: str, arm: str, **overrides) -> GPTConfig:
        if preset not in GPT_PRESETS:
            raise ValueError(f"unknown preset {preset!r}; choose from {sorted(GPT_PRESETS)}")
        if arm not in GPT_ARMS:
            raise ValueError(f"unknown arm {arm!r}; choose from {sorted(GPT_ARMS)}")
        attn_mode, ffn_mode = GPT_ARMS[arm]
        kw = dict(GPT_PRESETS[preset], attn_mode=attn_mode, ffn_mode=ffn_mode)
        kw.update(overrides)
        return cls(**kw)

    def to_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def _precompute_rope(seq_len: int, head_dim: int, base: float = 10000.0, device=None) -> tuple[Tensor, Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (T, hd/2)
    return torch.cos(freqs)[None, None, :, :], torch.sin(freqs)[None, None, :, :]


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    # x: (B, nh, T, hd), cos/sin: (1, 1, T, hd/2)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c = cos.to(dtype=x.dtype)
    s = sin.to(dtype=x.dtype)
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    return torch.stack((y1, y2), dim=-1).flatten(-2)


class CliffordGPTAttention(nn.Module):
    """Multi-head causal FlashAttention with optional native-M4 Cl(3, 1) gated composition."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError(f"d_model={cfg.d_model} not divisible by n_heads={cfg.n_heads}")
        head_dim = cfg.d_model // cfg.n_heads
        if head_dim % 16 != 0:
            raise ValueError(f"head_dim={head_dim} must be divisible by 16 for Cl(3, 1)")

        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = head_dim
        self.num_mvs = cfg.d_model // 16
        self.mode = cfg.attn_mode
        self.m4_backend = cfg.m4_backend
        self.eps = cfg.eps
        if self.mode.startswith("headsplit") and self.n_heads % 2 != 0:
            raise ValueError(f"headsplit attention requires even n_heads, got {self.n_heads}")
        self.split_m = (self.n_heads // 2) * (head_dim // 16)

        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.q_norm = RMSNorm(head_dim, eps=cfg.eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(head_dim, eps=cfg.eps) if cfg.qk_norm else None

        self.res_gate: nn.Parameter | None = None
        self.gate_proj: nn.Linear | None = None
        if self.mode in ("diag-res-gate", "geo-gate", "headsplit-gate"):
            # Zero-init -> sigmoid(0) = 0.5 exact balanced 50/50 variance-preserving blend.
            self.res_gate = nn.Parameter(torch.zeros(self.num_mvs))
        elif self.mode == "hybrid-gate":
            # Zero-init -> softmax(0, 0, 0) = (1/3, 1/3, 1/3) exact balanced Copy / Diag / Cl(3,1) blend.
            self.res_gate = nn.Parameter(torch.zeros(self.num_mvs, 3))
        elif self.mode in ("diag-tok-gate", "geo-tok-gate", "headsplit-tok-gate"):
            # Zero-init weight & bias -> step-0 token gate is identically 0.5 everywhere.
            self.gate_proj = nn.Linear(cfg.d_model, self.num_mvs, bias=True)
            nn.init.zeros_(self.gate_proj.weight)
            nn.init.zeros_(self.gate_proj.bias)
        elif self.mode == "hybrid-tok-gate":
            # Zero-init weight & bias -> step-0 3-way simplex is identically (1/3, 1/3, 1/3) everywhere.
            self.gate_proj = nn.Linear(cfg.d_model, self.num_mvs * 3, bias=True)
            nn.init.zeros_(self.gate_proj.weight)
            nn.init.zeros_(self.gate_proj.bias)

    def _compose(self, x: Tensor, q_mv: Tensor, c_mv: Tensor) -> tuple[Tensor, Tensor | None]:
        if self.mode == "std":
            return c_mv, None

        if self.mode in ("diag-res-gate", "diag-tok-gate"):
            q_rms = (q_mv.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).sqrt().to(q_mv.dtype)
            q_hat = q_mv / q_rms
            prod = q_hat * c_mv
            if self.mode == "diag-res-gate":
                assert self.res_gate is not None
                g = torch.sigmoid(self.res_gate.float())[None, None, :, None]
            else:
                assert self.gate_proj is not None
                g = torch.sigmoid(self.gate_proj(x).float()).unsqueeze(-1)
            denom = ((1.0 - g).pow(2) + g.pow(2)).sqrt()
            y = ((1.0 - g) / denom).to(c_mv.dtype) * c_mv + (g / denom).to(c_mv.dtype) * prod
            return y, g.detach().squeeze(-1) if self.mode == "diag-tok-gate" else g

        if self.mode == "geo-gate":
            assert self.res_gate is not None
            y = m4_geo_gate(q_mv, c_mv, self.res_gate, eps=self.eps, backend=self.m4_backend)
            return y, torch.sigmoid(self.res_gate.detach().float())

        if self.mode == "geo-tok-gate":
            assert self.gate_proj is not None
            logits = self.gate_proj(x)  # (B, T, M)
            y = m4_geo_gate(q_mv, c_mv, logits, eps=self.eps, backend=self.m4_backend)
            return y, torch.sigmoid(logits.detach().float())

        if self.mode == "hybrid-gate":
            assert self.res_gate is not None
            y = m4_hybrid_gate(q_mv, c_mv, self.res_gate, eps=self.eps, backend=self.m4_backend)
            return y, torch.softmax(self.res_gate.detach().float(), dim=-1)

        if self.mode == "hybrid-tok-gate":
            assert self.gate_proj is not None
            logits = self.gate_proj(x).view(x.shape[0], x.shape[1], self.num_mvs, 3)
            y = m4_hybrid_gate(q_mv, c_mv, logits, eps=self.eps, backend=self.m4_backend)
            return y, torch.softmax(logits.detach().float(), dim=-1)

        if self.mode == "headsplit-gate":
            assert self.res_gate is not None
            y = m4_headsplit_gate(q_mv, c_mv, self.res_gate, self.split_m, eps=self.eps, backend=self.m4_backend)
            return y, torch.sigmoid(self.res_gate.detach().float())

        if self.mode == "headsplit-tok-gate":
            assert self.gate_proj is not None
            logits = self.gate_proj(x)  # (B, T, M)
            y = m4_headsplit_gate(q_mv, c_mv, logits, self.split_m, eps=self.eps, backend=self.m4_backend)
            return y, torch.sigmoid(logits.detach().float())

        raise ValueError(f"unknown attn_mode {self.mode!r}")

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        return_intermediates: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        # Pre-RoPE query multivector (position-invariant geometric operator).
        q_mv = q.view(b, t, self.num_mvs, 16)

        qh = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        kh = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        vh = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            qh = self.q_norm(qh)
            kh = self.k_norm(kh)

        qh = _apply_rope(qh, cos, sin)
        kh = _apply_rope(kh, cos, sin)

        ch = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
        c_mv = ch.transpose(1, 2).contiguous().view(b, t, self.num_mvs, 16)

        y_mv, gate_vals = self._compose(x, q_mv, c_mv)
        out = self.proj(y_mv.view(b, t, c))

        if not return_intermediates:
            return out
        inter = {
            "q_m4": q_mv,
            "k_m4": k.view(b, t, self.num_mvs, 16),
            "v_m4": v.view(b, t, self.num_mvs, 16),
            "context_m4": c_mv,
            "composed_m4": y_mv,
            "q_blade": m4_to_blades(q_mv, 3, 1),
            "context_blade": m4_to_blades(c_mv, 3, 1),
            "composed_blade": m4_to_blades(y_mv, 3, 1),
        }
        if gate_vals is not None:
            inter["gate"] = gate_vals
        return out, inter


class CliffordGPTMLP(nn.Module):
    """Exact iso-parameter SwiGLU vs. activation-free Cl(3, 1) native-M4 GeoGLU."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        if cfg.ffn_mode not in ("swiglu", "geoglu"):
            raise ValueError(f"unknown ffn_mode {cfg.ffn_mode!r}")
        if cfg.d_ff % 16 != 0:
            raise ValueError(f"d_ff={cfg.d_ff} must be divisible by 16 for Cl(3, 1) GeoGLU")
        self.d_ff = cfg.d_ff
        self.num_mvs = cfg.d_ff // 16
        self.mode = cfg.ffn_mode
        self.m4_backend = cfg.m4_backend
        # Fused u, v projection -> single GEMM for both SwiGLU and GeoGLU.
        self.w_uv = nn.Linear(cfg.d_model, 2 * cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: Tensor, return_intermediates: bool = False) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        u, v = self.w_uv(x).chunk(2, dim=-1)
        if self.mode == "swiglu":
            h = F.silu(u) * v
            out = self.w_down(h)
            if not return_intermediates:
                return out
            return out, {"u": u, "v": v, "h": h}

        b, t, _ = x.shape
        u_mv = u.view(b, t, self.num_mvs, 16)
        v_mv = v.view(b, t, self.num_mvs, 16)
        h_mv = m4_mul(u_mv, v_mv, backend=self.m4_backend)
        out = self.w_down(h_mv.view(b, t, self.d_ff))
        if not return_intermediates:
            return out
        return out, {
            "u_m4": u_mv,
            "v_m4": v_mv,
            "h_m4": h_mv,
            "u_blade": m4_to_blades(u_mv, 3, 1),
            "v_blade": m4_to_blades(v_mv, 3, 1),
            "h_blade": m4_to_blades(h_mv, 3, 1),
        }


class CliffordGPTBlock(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = RMSNorm(cfg.d_model, eps=cfg.eps)
        self.attn = CliffordGPTAttention(cfg)
        self.ln2 = RMSNorm(cfg.d_model, eps=cfg.eps)
        self.mlp = CliffordGPTMLP(cfg)

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        return_intermediates: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, dict[str, Tensor]]]:
        if not return_intermediates:
            x = x + self.attn(self.ln1(x), cos, sin)
            x = x + self.mlp(self.ln2(x))
            return x
        a_out, a_inter = self.attn(self.ln1(x), cos, sin, return_intermediates=True)
        x = x + a_out
        m_out, m_inter = self.mlp(self.ln2(x), return_intermediates=True)
        x = x + m_out
        return x, {"attn": a_inter, "mlp": m_inter}


class CliffordGPT(nn.Module):
    """Causal GPT-scale language model with weight tying, RoPE, and optional Cl(3, 1) STA."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([CliffordGPTBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = RMSNorm(cfg.d_model, eps=cfg.eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = _precompute_rope(cfg.context_len, cfg.d_model // cfg.n_heads, base=cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        residual_std = 0.02 / math.sqrt(2.0 * self.cfg.n_layers)
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                if name.endswith("gate_proj"):
                    # Keep token-conditioned gate strictly zero-init -> g(x) == 0.5 at step 0.
                    nn.init.zeros_(mod.weight)
                    if mod.bias is not None:
                        nn.init.zeros_(mod.bias)
                    continue
                std = residual_std if (name.endswith("attn.proj") or name.endswith("mlp.w_down")) else 0.02
                nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)

    def count_params(self) -> tuple[int, int]:
        """Return ``(total_params, non_embedding_params)`` counting tied weights once."""
        total = sum(p.numel() for p in self.parameters())
        emb = self.tok_emb.weight.numel()
        return total, total - emb

    def forward(
        self,
        idx: Tensor,
        targets: Tensor | None = None,
        return_intermediates: bool = False,
    ) -> tuple[Tensor, Tensor | None] | tuple[Tensor, Tensor | None, list[dict]]:
        _, t = idx.shape
        if t > self.cfg.context_len:
            raise ValueError(f"sequence length {t} exceeds context_len={self.cfg.context_len}")
        cos = self.rope_cos[:, :, :t, :]
        sin = self.rope_sin[:, :, :t, :]

        x = self.tok_emb(idx)
        inters: list[dict] = []
        for blk in self.blocks:
            if return_intermediates:
                x, blk_inter = blk(x, cos, sin, return_intermediates=True)
                inters.append(blk_inter)
            else:
                x = blk(x, cos, sin)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

        if return_intermediates:
            return logits, loss, inters
        return logits, loss

    def configure_optimizers(
        self,
        lr: float,
        weight_decay: float = 0.1,
        betas: tuple[float, float] = (0.9, 0.95),
        device_type: str = "cuda",
    ) -> torch.optim.Optimizer:
        decay_params: list[nn.Parameter] = []
        nodecay_params: list[nn.Parameter] = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            # Do not decay 1D params (RMSNorm, gate logits, biases) or token-gate projection.
            if p.ndim < 2 or "gate_proj" in name or "res_gate" in name:
                nodecay_params.append(p)
            else:
                decay_params.append(p)

        groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        use_fused = device_type == "cuda"
        return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=use_fused)

    @torch.no_grad()
    def head_gate_summary(self) -> dict[str, object] | None:
        """Return per-layer & per-head static gate values (2-way sigmoid or 3-way hybrid simplex)."""
        mvs_per_head = (self.cfg.d_model // self.cfg.n_heads) // 16
        if self.cfg.attn_mode == "hybrid-gate":
            per_layer_triples: list[list[float]] = []
            per_head_triples: list[list[list[float]]] = []
            all_c: list[float] = []
            all_d: list[float] = []
            all_s: list[float] = []
            for blk in self.blocks:
                rg = blk.attn.res_gate
                assert rg is not None
                w = torch.softmax(rg.detach().float(), dim=-1).cpu()  # (M, 3) -> copy, diag, sta
                per_layer_triples.append([round(float(v), 4) for v in w.mean(dim=0).tolist()])
                wh = w.view(self.cfg.n_heads, mvs_per_head, 3).mean(dim=1)
                per_head_triples.append([[round(float(x), 4) for x in row] for row in wh.tolist()])
                all_c.extend(w[:, 0].tolist())
                all_d.extend(w[:, 1].tolist())
                all_s.extend(w[:, 2].tolist())
            # Keep mean/min/max pointing to w_sta so existing logs print cleanly, plus full 3-way breakdown!
            return {
                "kind": "hybrid3",
                "mean": round(sum(all_s) / len(all_s), 4),
                "min": round(min(all_s), 4),
                "max": round(max(all_s), 4),
                "mean_copy": round(sum(all_c) / len(all_c), 4),
                "mean_diag": round(sum(all_d) / len(all_d), 4),
                "mean_sta": round(sum(all_s) / len(all_s), 4),
                "per_layer_mean": [t[2] for t in per_layer_triples],
                "per_layer_simplex": per_layer_triples,
                "per_head_simplex": per_head_triples,
            }

        if self.cfg.attn_mode not in ("diag-res-gate", "geo-gate", "headsplit-gate"):
            return None
        per_layer_means: list[float] = []
        per_head_matrix: list[list[float]] = []
        all_vals: list[float] = []
        for blk in self.blocks:
            rg = blk.attn.res_gate
            assert rg is not None
            g = torch.sigmoid(rg.detach().float()).cpu()  # (num_mvs,)
            per_layer_means.append(round(float(g.mean()), 4))
            # Average the 4 multivectors inside each attention head for head-level summary
            g_heads = g.view(self.cfg.n_heads, mvs_per_head).mean(dim=-1)
            per_head_matrix.append([round(float(v), 4) for v in g_heads.tolist()])
            all_vals.extend(g.tolist())
        return {
            "mean": round(sum(all_vals) / len(all_vals), 4),
            "min": round(min(all_vals), 4),
            "max": round(max(all_vals), 4),
            "per_layer_mean": per_layer_means,
            "per_head_mean": per_head_matrix,
        }

    @torch.no_grad()
    def generate(
        self,
        idx: Tensor,
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: int = 50,
    ) -> Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.context_len :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, nxt), dim=1)
        return idx
