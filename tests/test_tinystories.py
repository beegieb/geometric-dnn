from __future__ import annotations

import torch

from gdnn.experiments.seq_clifford import count_params
from gdnn.experiments.tinystories_clifford import (
    TS_ARMS,
    NanoLM,
    build_corpus_from_texts,
    format_linguistic_probe_md,
    format_tinystories_report,
    probe_tinystories_linguistics,
    tokenize_story,
    train_lm_one,
)


def _synthetic_stories() -> tuple[list[str], list[str]]:
    base = [
        "Once upon a time, there was a happy little girl and a big dog in the park.",
        "The boy ran under the tall tree and jumped over a small red box because he was excited.",
        "Mom and Dad smiled when the cat climbed up the house and sat on the bed.",
        "The bird flew inside the door and never felt sad or angry, not even at night.",
        "Before the king danced, the brave princess gave him a shiny blue ball and a sweet cake.",
    ]
    return base * 80, base * 20


def test_tokenizer_and_corpus_building():
    toks = tokenize_story("Once upon a time, Lily's dog ran!")
    assert toks == ["once", "upon", "a", "time", ",", "lily's", "dog", "ran", "!"]

    tr, va = _synthetic_stories()
    corpus = build_corpus_from_texts(tr, va, vocab_size=128)
    assert corpus.train_stories == len(tr)
    assert corpus.val_stories == len(va)
    assert corpus.unk_rate_train < 0.05
    groups = corpus.vocab.groups_indices()
    assert "characters" in groups and "spatial_preps" in groups and "negation_logic" in groups


def test_nanolm_iso_params_and_end_to_end_smoke():
    base = NanoLM("dense-gelu", vocab_size=256, context_len=32, d_model=64, layers=2, attn_heads=4, n=3)
    base_ffn = count_params(base)["ffn"]
    for arm in TS_ARMS:
        m = NanoLM(arm, vocab_size=256, context_len=32, d_model=64, layers=2, attn_heads=4, n=3)
        pinfo = count_params(m)
        assert abs(pinfo["ffn"] - base_ffn) / base_ffn < 0.05
        assert m.head.weight is m.tok_emb.weight  # weight tying verified

    tr, va = _synthetic_stories()
    corpus = build_corpus_from_texts(tr, va, vocab_size=128)
    rows = []
    probes = {}
    for arm in ("dense-swiglu", "dense-geoglu", "dense-sandwich"):
        res, model = train_lm_one(
            corpus,
            arm=arm,
            n=3,
            d_model=32,
            layers=2,
            attn_heads=2,
            context_len=24,
            steps=6,
            batch_size=8,
            eval_every=3,
            eval_batches=2,
            seed=1,
            device="cpu",
            return_model=True,
        )
        assert res.best_val_loss > 0.0 and res.best_val_ppl >= 1.0
        assert len(res.samples) == 3
        rows.append(res.__dict__)
        probes[arm] = probe_tinystories_linguistics(model, corpus, context_len=24, num_chunks=4)

    rep = format_tinystories_report(rows, ["dense-swiglu", "dense-geoglu", "dense-sandwich"], corpus)
    assert "Sample-Efficiency Curve" in rep
    pmd = format_linguistic_probe_md(probes)
    assert "Antonym 3D Angles" in pmd


def test_nanolm_clifford_attention_iso_params_and_probe():
    # Verify exact parameter parity at full TinyStories scale (d_model=192, attn_heads=6, layers=6)
    configs = [
        ("dense-swiglu", 3, 0, "std"),
        ("dense-swiglu", 3, 0, "diag-gate"),
        ("dense-swiglu", 3, 0, "geo"),
        ("dense-swiglu", 3, 0, "sandwich"),
        ("dense-swiglu", 3, 0, "scrambled"),
        ("dense-swiglu", 4, 1, "geo"),
        ("dense-swiglu", 4, 0, "scrambled"),
        ("dense-geoglu", 3, 0, "geo"),
        ("dense-geoglu", 4, 1, "geo"),
    ]
    counts = [
        count_params(
            NanoLM(ffn, vocab_size=2048, context_len=256, d_model=192, layers=6, attn_heads=6, n=n, q=q, attn_mode=am)
        )["total"]
        for ffn, n, q, am in configs
    ]
    assert len(set(counts)) == 1, f"TinyStories Phase 4B arms must be exact iso-param, got {counts}"

    # End-to-end smoke + attention probe on Cl(3,1) geo+dense-swiglu
    tr, va = _synthetic_stories()
    corpus = build_corpus_from_texts(tr, va, vocab_size=128)
    res, model = train_lm_one(
        corpus,
        arm="dense-swiglu",
        n=4,
        q=1,
        d_model=32,
        layers=2,
        attn_heads=2,
        context_len=24,
        steps=4,
        batch_size=8,
        eval_every=2,
        eval_batches=2,
        seed=1,
        device="cpu",
        return_model=True,
        attn_mode="geo",
    )
    assert res.attn_mode == "geo"
    pr = probe_tinystories_linguistics(model, corpus, context_len=24, num_chunks=4)
    assert "attn" in pr["layers"][0]
    assert "spacetime" in pr["layers"][0]["attn"]["q"]
    pmd = format_linguistic_probe_md({"geo+dense-swiglu[Cl(3,1)]": pr})
    assert "Live `[Q, C]` commutator ratio" in pmd
    assert "Cl(3, 1)" in pmd

