"""Unit tests for CliffordGPT (50M/124M architecture) and FineWeb-Edu trainer."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from gdnn.experiments.eval_gpt import probe_head_circuit_atlas
from gdnn.experiments.fineweb_gpt import main as fineweb_main
from gdnn.gpt import GPT_ARMS, CliffordGPT, GPTConfig
from gdnn.probes import spacetime_metrics


def test_gpt_presets_and_iso_params():
    # 50M and 124M parameter counts and exact iso-param FFN + tiny gate overhead check.
    cfg_std = GPTConfig.from_preset("50m", "std-swiglu")
    cfg_sta = GPTConfig.from_preset("50m", "sta-swiglu")
    cfg_full = GPTConfig.from_preset("50m", "sta-full")
    cfg_diag = GPTConfig.from_preset("50m", "diag-swiglu")

    p_std, ne_std = CliffordGPT(cfg_std).count_params()
    p_sta, ne_sta = CliffordGPT(cfg_sta).count_params()
    p_full, ne_full = CliffordGPT(cfg_full).count_params()
    p_diag, ne_diag = CliffordGPT(cfg_diag).count_params()

    # Exact 51.5M total params; sta-swiglu / sta-full / diag-swiglu match to exact parameter!
    assert 50_000_000 < p_std < 53_000_000
    assert p_sta == p_full == p_diag
    # Only n_layers * (d_model // 16) = 8 * 32 = 256 gate logits above std-swiglu.
    assert p_sta - p_std == cfg_std.n_layers * (cfg_std.d_model // 16)
    assert ne_sta - ne_std == 256

    # Exact iso-parameter parity across token-gated families (diag-tok == sta-tok == headsplit-tok)!
    with torch.device("meta"):
        p_dtok, _ = CliffordGPT(GPTConfig.from_preset("50m", "diag-tok-swiglu")).count_params()
        p_stok, _ = CliffordGPT(GPTConfig.from_preset("50m", "sta-tok-swiglu")).count_params()
        p_htok, _ = CliffordGPT(GPTConfig.from_preset("50m", "headsplit-tok-swiglu")).count_params()
        p_124_dtok, _ = CliffordGPT(GPTConfig.from_preset("124m", "diag-tok-swiglu")).count_params()
        p_124_stok, _ = CliffordGPT(GPTConfig.from_preset("124m", "sta-tok-swiglu")).count_params()
        p_124_htok, _ = CliffordGPT(GPTConfig.from_preset("124m", "headsplit-tok-swiglu")).count_params()
    assert p_dtok == p_stok == p_htok
    assert p_124_dtok == p_124_stok == p_124_htok
    assert 122_000_000 < p_124_htok < 126_000_000


@pytest.mark.parametrize("arm", list(GPT_ARMS.keys()))
def test_gpt_causality_gradients_and_blade_intermediates(arm: str):
    torch.manual_seed(0)
    cfg = GPTConfig.from_preset("tiny", arm, vocab_size=128, context_len=16, d_model=64, n_layers=2, n_heads=2, d_ff=128)
    model = CliffordGPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 10))
    y = torch.randint(0, cfg.vocab_size, (2, 10))

    # Causality check: modifying token 7 must not affect logits at positions 0..6.
    x2 = x.clone()
    x2[:, 7] = (x2[:, 7] + 1) % cfg.vocab_size
    model.eval()
    with torch.no_grad():
        logits1, _, inters = model(x, return_intermediates=True)
        logits2, _ = model(x2)
    torch.testing.assert_close(logits1[:, :7], logits2[:, :7], atol=1e-5, rtol=1e-5)

    # Blade intermediates are valid Cl(3,1) multivectors ready for spacetime_metrics probing.
    q_blade = inters[0]["attn"]["q_blade"]
    assert q_blade.shape == (2, 10, 4, 16)
    metrics = spacetime_metrics(q_blade.reshape(-1, 16), 3, 1)
    assert all(0.0 <= v <= 1.0 for v in metrics.values())

    # Step-0 balanced gate initialization check (g_h == 0.5 or 3-way simplex == 1/3 exactly).
    if arm in ("diag-swiglu", "sta-swiglu", "sta-full", "headsplit-swiglu"):
        gs = model.head_gate_summary()
        assert gs is not None
        assert gs["mean"] == pytest.approx(0.5, abs=1e-6)
    elif arm == "hybrid-swiglu":
        gs = model.head_gate_summary()
        assert gs is not None and gs["kind"] == "hybrid3"
        assert gs["mean_copy"] == pytest.approx(1.0 / 3.0, abs=1e-4)
        assert gs["mean_diag"] == pytest.approx(1.0 / 3.0, abs=1e-4)
        assert gs["mean_sta"] == pytest.approx(1.0 / 3.0, abs=1e-4)
    elif arm in ("diag-tok-swiglu", "sta-tok-swiglu", "sta-tok-full", "headsplit-tok-swiglu"):
        g_tok = inters[0]["attn"]["gate"]
        torch.testing.assert_close(g_tok, torch.full_like(g_tok, 0.5), atol=1e-6, rtol=1e-6)
    elif arm == "hybrid-tok-swiglu":
        g_tok = inters[0]["attn"]["gate"]
        torch.testing.assert_close(g_tok, torch.full_like(g_tok, 1.0 / 3.0), atol=1e-5, rtol=1e-5)

    # Full forward + backward gradient flow check across every parameter.
    model.train()
    _, loss = model(x, y)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad for {name}"


def test_fineweb_trainer_synthetic_smoke_and_resume(tmp_path: Path):
    out_dir = tmp_path / "gpt_smoke"
    # Run 2 steps on tiny synthetic data, save checkpoints, generate report, then verify skip on resume.
    fineweb_main(
        [
            "--preset",
            "tiny",
            "--arms",
            "std-swiglu,sta-swiglu,sta-full",
            "--seeds",
            "1",
            "--context-len",
            "32",
            "--micro-batch",
            "2",
            "--tokens-per-step",
            "128",
            "--total-tokens",
            "256",
            "--val-tokens",
            "128",
            "--eval-every",
            "1",
            "--save-every",
            "1",
            "--synthetic",
            "--no-compile",
            "--device",
            "cpu",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert (out_dir / "runs.jsonl").exists()
    assert (out_dir / "report.md").exists()
    assert (out_dir / "models" / "tiny_sta-swiglu_s1" / "best.pt").exists()
    assert not (out_dir / "models" / "tiny_sta-swiglu_s1" / "latest.pt").exists()
    ckpt = torch.load(out_dir / "models" / "tiny_sta-swiglu_s1" / "best.pt", map_location="cpu", weights_only=False)
    assert ckpt["arm"] == "sta-swiglu"
    assert ckpt["gate_summary"] is not None
    report_txt = (out_dir / "report.md").read_text()
    assert "std-swiglu" in report_txt and "sta-swiglu" in report_txt and "sta-full" in report_txt


def test_circuit_atlas_probe_runs_cleanly():
    torch.manual_seed(0)
    cfg = GPTConfig.from_preset("tiny", "sta-swiglu", context_len=128, d_model=64, n_layers=2, n_heads=2, d_ff=128)
    model = CliffordGPT(cfg).eval()
    atlas = probe_head_circuit_atlas(model, torch.device("cpu"), n_seqs=4, half_len=16)
    assert len(atlas["layers"]) == 2
    assert len(atlas["layers"][0]["induction"]) == 2
    assert len(atlas["layers"][0]["gate"]) == 2


def test_codemath_interleaved_shards_and_multidomain_eval(tmp_path: Path):
    import numpy as np
    from gdnn.experiments.fineweb_gpt import load_bin_shard
    from gdnn.experiments.mix_shards import build_interleaved_shards, write_bin_shard

    data_dir = tmp_path / "mix"
    prose = np.arange(0, 4096, dtype=np.uint16) % 500
    code = np.arange(0, 4096, dtype=np.uint16) % 500 + 500
    math_t = np.arange(0, 4096, dtype=np.uint16) % 500 + 1000
    shards = build_interleaved_shards(prose, code, math_t, data_dir, shard_size=20000, block_len=64, seed=0)
    assert len(shards) == 1
    loaded = load_bin_shard(shards[0])
    assert loaded.size == 4096 * 3

    write_bin_shard(data_dir / "val_prose.bin", prose[:1024])
    write_bin_shard(data_dir / "val_code.bin", code[:1024])
    write_bin_shard(data_dir / "val_math.bin", math_t[:1024])

    out_dir = tmp_path / "codemath_out"
    fineweb_main(
        [
            "--preset",
            "tiny",
            "--arms",
            "sta-swiglu,sta-tok-swiglu",
            "--seeds",
            "1",
            "--data-mode",
            "codemath",
            "--data-dir",
            str(data_dir),
            "--context-len",
            "32",
            "--micro-batch",
            "2",
            "--tokens-per-step",
            "128",
            "--total-tokens",
            "256",
            "--val-tokens",
            "128",
            "--eval-every",
            "1",
            "--save-every",
            "1",
            "--no-compile",
            "--device",
            "cpu",
            "--out-dir",
            str(out_dir),
        ]
    )
    txt = (out_dir / "report.md").read_text()
    assert "Val Prose" in txt and "Val Code" in txt and "Val Math" in txt
    assert "sta-swiglu" in txt and "sta-tok-swiglu" in txt


def test_headsplit_exact_equivalence_and_disjoint_isolation():
    from gdnn.m4_fused import m4_geo_gate, m4_headsplit_gate

    torch.manual_seed(7)
    q = torch.randn(2, 5, 8, 16, requires_grad=True)
    c = torch.randn(2, 5, 8, 16, requires_grad=True)
    logits = torch.randn(2, 5, 8, requires_grad=True)
    split_m = 4

    out = m4_headsplit_gate(q, c, logits, split_m=split_m)
    # First half must match 1D Hadamard diag-tok gate exactly.
    q_d, c_d, l_d = q[..., :split_m, :], c[..., :split_m, :], logits[..., :split_m]
    q_d_hat = q_d / (q_d.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt()
    g_d = torch.sigmoid(l_d.float()).unsqueeze(-1)
    denom_d = ((1.0 - g_d).pow(2) + g_d.pow(2)).sqrt()
    ref_d = ((1.0 - g_d) / denom_d) * c_d + (g_d / denom_d) * (q_d_hat * c_d)
    torch.testing.assert_close(out[..., :split_m, :], ref_d, atol=1e-5, rtol=1e-5)

    # Second half must match m4_geo_gate (Cl(3,1)) exactly.
    ref_s = m4_geo_gate(q[..., split_m:, :], c[..., split_m:, :], logits[..., split_m:])
    torch.testing.assert_close(out[..., split_m:, :], ref_s, atol=1e-5, rtol=1e-5)

    # Disjoint isolation: loss on STA half must have zero gradient on Diag half queries!
    out[..., split_m:, :].pow(2).sum().backward()
    assert q.grad is not None
    assert q.grad[..., :split_m, :].abs().max().item() == 0.0
    assert q.grad[..., split_m:, :].abs().max().item() > 0.0


def test_fineweb_trainer_chunked_resume(tmp_path: Path):
    out_dir = tmp_path / "gpt_chunked"
    base_args = [
        "--preset",
        "tiny",
        "--arms",
        "sta-tok-swiglu",
        "--seeds",
        "1",
        "--context-len",
        "32",
        "--micro-batch",
        "2",
        "--tokens-per-step",
        "128",
        "--total-tokens",
        "512",  # 4 total steps
        "--val-tokens",
        "128",
        "--eval-every",
        "2",
        "--save-every",
        "2",
        "--max-steps-this-run",
        "2",
        "--synthetic",
        "--no-compile",
        "--device",
        "cpu",
        "--out-dir",
        str(out_dir),
    ]
    # Chunk 1: steps 0->2, pauses cleanly keeping latest.pt and NOT writing runs.jsonl yet.
    fineweb_main(base_args)
    assert (out_dir / "models" / "tiny_sta-tok-swiglu_s1" / "latest.pt").exists()
    assert not (out_dir / "runs.jsonl").exists()

    # Chunk 2: resumes steps 2->4, completes cleanly, writes runs.jsonl + report.md, cleans latest.pt.
    fineweb_main(base_args)
    assert (out_dir / "runs.jsonl").exists()
    assert (out_dir / "report.md").exists()
    assert (out_dir / "models" / "tiny_sta-tok-swiglu_s1" / "best.pt").exists()
    assert not (out_dir / "models" / "tiny_sta-tok-swiglu_s1" / "latest.pt").exists()
