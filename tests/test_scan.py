from __future__ import annotations

import pytest
import torch

from gdnn.experiments.scan_clifford import (
    EOS_ID,
    SCAN_ARMS,
    SCAN_SPLITS,
    SEP_ID,
    TOK2ID,
    VOCAB,
    ScanNanoTransformer,
    eval_autoregressive_exact,
    generate_all_scan,
    make_scan_dataset,
    train_scan_one,
)
from gdnn.experiments.seq_clifford import count_params


def test_scan_grammar_exact_count_and_canonical_examples():
    pairs = generate_all_scan()
    assert len(pairs) == 20_910
    lookup = {" ".join(cmd): acts for cmd, acts in pairs}
    assert len(lookup) == 20_910  # every command is unique

    assert lookup["jump"] == ["I_JUMP"]
    assert lookup["jump opposite left twice"] == [
        "I_TURN_LEFT", "I_TURN_LEFT", "I_JUMP",
        "I_TURN_LEFT", "I_TURN_LEFT", "I_JUMP",
    ]
    assert lookup["turn around right"] == ["I_TURN_RIGHT"] * 4
    # 'after' reverses execution order!
    assert lookup["walk left after run right"] == [
        "I_TURN_RIGHT", "I_RUN", "I_TURN_LEFT", "I_WALK"
    ]
    assert lookup["walk left and run right"] == [
        "I_TURN_LEFT", "I_WALK", "I_TURN_RIGHT", "I_RUN"
    ]


@pytest.mark.parametrize("split", SCAN_SPLITS)
def test_scan_splits_have_zero_leakage(split: str):
    ds = make_scan_dataset(split=split, train_size=200, val_size=64, test_size=64, seed=0)
    tr_p = {tuple(p) for p in ds.train.prompts}
    va_p = {tuple(p) for p in ds.val.prompts}
    te_p = {tuple(p) for p in ds.test.prompts}
    assert tr_p.isdisjoint(va_p)
    assert tr_p.isdisjoint(te_p)
    assert va_p.isdisjoint(te_p)

    if split == "addprim_jump":
        jump_id = TOK2ID["jump"]
        # Train may ONLY contain bare ['jump', '<SEP>'], never composed jump commands.
        for p in tr_p:
            if jump_id in p:
                assert p == (jump_id, SEP_ID)
        # Val must contain ZERO jump commands; test must contain ONLY composed jump commands.
        assert all(jump_id not in p for p in va_p)
        assert all(jump_id in p and p != (jump_id, SEP_ID) for p in te_p)

    if split == "length":
        # targets include <EOS>, so action count is len(t) - 1.
        assert all(len(t) - 1 <= 22 for t in ds.train.targets)
        assert all(len(t) - 1 >= 24 for t in ds.test.targets)


def test_scan_transformer_iso_params_and_smoke():
    base = ScanNanoTransformer("dense-gelu", d_model=96, layers=3, n=3)
    base_ffn = count_params(base)["ffn"]
    for arm in SCAN_ARMS:
        m = ScanNanoTransformer(arm, d_model=96, layers=3, n=3)
        pinfo = count_params(m)
        assert abs(pinfo["ffn"] - base_ffn) / base_ffn < 0.05

    ds = make_scan_dataset("simple", train_size=64, val_size=16, test_size=16, seed=0)
    res, model = train_scan_one(
        ds, arm="dense-sandwich", d_model=48, layers=2, attn_heads=2, n=3,
        steps=10, batch_size=32, device="cpu", return_model=True,
    )
    assert 0.0 <= res.test_gen_exact_acc <= 1.0
    exact = eval_autoregressive_exact(model, ds.test, torch.device("cpu"))
    assert exact == pytest.approx(res.test_gen_exact_acc)
